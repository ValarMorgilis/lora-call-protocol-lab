r"""
Шаг 10: нативный сервинг LoRA-адаптера — FastAPI + transformers/peft, без Docker/vLLM
(решение от 2026-12-11; продакшн-опыт с vLLM есть отдельно и в репо не дублируется).

OpenAI-совместимый API:
  GET  /health                 — статус модели/адаптера/GPU
  GET  /v1/models              — список моделей (base и fine-tuned)
  POST /v1/chat/completions    — генерация (stream=false; stream=true пока 501, см. ниже)

Если загружен адаптер, сервер отдаёт ДВЕ модели под одним процессом:
  qwen2.5-7b-instruct      — база (адаптер выключен через peft disable_adapters)
  <adapter-name>           — база + LoRA (по умолчанию имя "qwen2.5-7b-protocol-ft")
Это позволяет делать честный A/B "до/после" без перезапуска и второй загрузки.

Запуск (из venv C:\WorkArea\venvs\lora-lab):
  python server.py --adapter D:\LLM\data\lora-lab\adapters\qwen25_7b_v1\adapter --gpu 0
  # без --adapter поднимается чистая база

ВАЖНОЕ ограничение этого окружения — почему генерация идёт в ГЛАВНОМ потоке:
  Колёса torch 2.14.1+cu130 для CPython 3.15 (cp315) собраны со старыми заголовками,
  и ПЕРВАЯ ЖЕ tensor-операция в любом неглавном потоке роняет процесс access
  violation'ом без исключения (pytorch/pytorch#200779, #201944; main-thread работает).
  Поэтому:
    - генерация вызывается прямо из async-endpoint'а, т.е. в главном потоке event
      loop'а uvicorn (во время генерации цикл занят — для одно пользовательской
      лаборатории с одной GPU это приемлемо; запросы и так сериализуются);
    - stream=true возвращает 501: честный токен-стриминг требует либо фонового
      потока (сломан багом torch), либо генерации в отдельном процессе (IPC) —
      вернём, когда обновим torch до сборки с исправленными cp315-колёсами
      (проверить: python -c "import torch, threading; ..." smoke из README);
    - sync-endpoints (/health, /v1/models) threadpool-safe: tensor-операций не делают.

Прочие особенности под эту лабораторию:
  - USE_HUB_KERNELS=NO выставляется до загрузки (transformers 5.x иначе тянет
    hub-кернелы по сети — см. баги-заметки в STATUS.md, п.7);
  - CUDA_VISIBLE_DEVICES фиксирует одну карту ДО инициализации CUDA (та же причина,
    что и в train_lora.py: вторая карта остаётся свободной);
  - переключение base/ft-адаптеров и генерация сериализованы (одна GPU; под
    однопоточным event loop'ом лок — страховка на случай будущего рефакторинга).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# FastAPI-импорты на уровне модуля (не внутри create_app): из-за
# `from __future__ import annotations` аннотации разрешаются лениво, и локальный
# импорт Request FastAPI не видит — эндпоинт «request» превращается в query-параметр.
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

HERE = Path(__file__).parent

DEFAULT_MODEL_PATH = r"D:\LLM\LLM_models\Qwen2.5-7B-Instruct"
DEFAULT_ADAPTER_NAME = "qwen2.5-7b-protocol-ft"


def load_model(args):
    """Загрузить базу (+адаптер) на одну GPU. Вызывается до старта сервера."""
    # одна карта процессу видна как cuda:0 — вторая не трогается (см. train_lora.py)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    print(f"Загружаю базу {args.model_path} (4-bit NF4, cuda:0) ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"База загружена за {time.time() - t0:.1f} с")

    adapter_loaded = False
    if args.adapter:
        from peft import PeftModel
        adapter_path = Path(args.adapter)
        if not (adapter_path / "adapter_config.json").exists():
            raise SystemExit(f"В {adapter_path} нет adapter_config.json — это не каталог адаптера?")
        print(f"Подключаю адаптер {adapter_path} ...")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        adapter_loaded = True
        model.eval()

    return torch, model, tokenizer, adapter_loaded


# ---------- состояние сервера (инициализируется в main) ----------

class ServerState:
    torch = None
    model = None
    tokenizer = None
    adapter_loaded = False
    base_name = "qwen2.5-7b-instruct"
    ft_name = DEFAULT_ADAPTER_NAME
    gen_lock = threading.Lock()  # сериализация генерации + переключения адаптеров
    request_count = 0


def model_names() -> list[str]:
    return [ServerState.base_name, ServerState.ft_name] if ServerState.adapter_loaded \
        else [ServerState.base_name]


def resolve_model(name: str | None) -> tuple[str, bool]:
    """Имя модели из запроса → (каноническое имя, включать ли адаптер)."""
    names = model_names()
    if name in (None, "", "auto"):
        return names[-1], ServerState.adapter_loaded
    if name not in names:
        raise KeyError(name)
    if not ServerState.adapter_loaded:
        return name, False
    return name, name == ServerState.ft_name


# ---------- генерация ----------

def build_prompt(messages: list[dict]) -> str:
    return ServerState.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


def generate_blocking(prompt_ids, max_new_tokens: int, temperature: float,
                      top_p: float | None, use_adapter: bool | None = None) -> dict:
    """Одна генерация. Вызывать ИЗ ГЛАВНОГО ПОТОКА (см. docstring модуля про cp315-баг).

    Переключение адаптеров — под тем же локом, что и генерация: иначе конкурентные
    запросы (base vs ft) успели бы перепутать состояние модели.
    Возвращает {'text', 'completion_tokens'}.
    """
    model = ServerState.model
    device = next(model.parameters()).device

    inputs = {k: v.to(device) for k, v in prompt_ids.items()}
    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        pad_token_id=ServerState.tokenizer.pad_token_id,
    )
    if temperature > 0:
        gen_kwargs["temperature"] = max(temperature, 1e-5)
    if top_p is not None:
        gen_kwargs["top_p"] = top_p

    with ServerState.gen_lock:
        if use_adapter is not None and ServerState.adapter_loaded:
            # PeftModel не имеет transformers-метода enable_adapters() (__getattr__ уводит
            # к базовой модели, где флаг не выставлен → "No adapter loaded"); у peft-обёртки
            # правильный API — enable_adapter_layers()/disable_adapter_layers().
            if use_adapter:
                model.enable_adapter_layers()
            else:
                model.disable_adapter_layers()
        output = model.generate(**gen_kwargs)

    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    text = ServerState.tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {"text": text, "completion_tokens": int(new_tokens.shape[-1])}


# ---------- FastAPI-приложение ----------

def create_app() -> "object":
    app = FastAPI(title="LoRA protocol serving", version="1.0")

    @app.get("/health")
    def health():
        # sync-endpoint: FastAPI выполнит его в threadpool'е — tensor-операций здесь нет,
        # поэтому cp315-баг torch (см. docstring) не задевает.
        return {
            "status": "ok",
            "models": model_names(),
            "adapter_loaded": ServerState.adapter_loaded,
            "gpu_visible_as": "cuda:0 (одна карта через CUDA_VISIBLE_DEVICES)",
            "requests_served": ServerState.request_count,
        }

    @app.get("/v1/models")
    def list_models():
        created = int(datetime.now(timezone.utc).timestamp())
        return {"object": "list", "data": [
            {"id": name, "object": "model", "created": created,
             "owned_by": "ai-career-labs"} for name in model_names()
        ]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse({"error": {"message": "invalid JSON body"}}, status_code=400)

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return JSONResponse({"error": {"message": "'messages' обязателен (список чата)"}},
                                status_code=400)

        try:
            canonical_name, use_adapter = resolve_model(body.get("model"))
        except KeyError:
            return JSONResponse(
                {"error": {"message": f"модель не найдена: {body.get('model')}",
                           "available": model_names()}}, status_code=404)

        if body.get("stream"):
            # Честный токен-стриминг требует фоновый поток/процесс; в этом окружении
            # torch cp315 роняет неглавные потоки (pytorch#200779). См. docstring модуля.
            return JSONResponse(
                {"error": {
                    "message": "stream=true пока не поддерживается: генерация в фоновом "
                               "потоке невозможна из-за бага torch 2.14.1 cp315 на Python 3.15 "
                               "(pytorch/pytorch#200779). Используйте stream=false; стриминг "
                               "вернётся после обновления torch или перехода на процесс-воркер.",
                    "available": model_names()}},
                status_code=501)

        max_new_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        temperature = float(body.get("temperature", 0.0))  # 0 = greedy, детерминированно
        top_p = body.get("top_p")

        prompt_text = build_prompt(messages)
        prompt_ids = ServerState.tokenizer(prompt_text, return_tensors="pt")

        ServerState.request_count += 1
        # генерация прямо в главном потоке event loop'а — намеренно (cp315-баг torch):
        # на время генерации сервер не принимает новые запросы, для одной GPU это норм.
        result = generate_blocking(prompt_ids, max_new_tokens, temperature, top_p,
                                   use_adapter=use_adapter)

        prompt_len = int(prompt_ids["input_ids"].shape[1])
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": canonical_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": result["completion_tokens"],
                "total_tokens": prompt_len + result["completion_tokens"],
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-совместимый сервинг LoRA (FastAPI)")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="локальная база (safetensors)")
    parser.add_argument("--adapter", default=None,
                        help="каталог адаптера (…\\adapter); без него — чистая база")
    parser.add_argument("--ft-name", default=DEFAULT_ADAPTER_NAME, help="имя fine-tuned модели в API")
    parser.add_argument("--gpu", type=int, default=0, help="физический индекс GPU")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8123)
    args = parser.parse_args()

    torch, model, tokenizer, adapter_loaded = load_model(args)

    ServerState.torch = torch
    ServerState.model = model
    ServerState.tokenizer = tokenizer
    ServerState.adapter_loaded = adapter_loaded
    ServerState.ft_name = args.ft_name

    import uvicorn
    app = create_app()
    print(f"Сервер: http://{args.host}:{args.port} | модели: {model_names()}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()