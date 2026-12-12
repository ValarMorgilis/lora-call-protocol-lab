r"""
Инференс по eval-датасету: модель (база ± LoRA-адаптер) → predictions.jsonl.

Мост между обучением (шаг 8) и оценкой (шаг 9): field_metrics.py и llm_judge.py
ожидают на входе {"id", "input", "output": <текст модели>}. Для честного A/B
«до/после» запускаем скрипт ДВАЖДЫ с одними и теми же весами:
  --predict-as ft   (адаптер включён)  → predictions_ft.jsonl
  --predict-as base (адаптер выключен через peft) → predictions_base.jsonl

Системный промпт и путь к датасету по умолчанию берутся из yaml-конфига обучения
(data.system_prompt / data.eval) — чтобы инференс был консистентен с обучением.

Особенности окружения (те же, что в train_lora.py/server.py):
  - CUDA_VISIBLE_DEVICES = одна карта до инициализации CUDA;
  - USE_HUB_KERNELS=NO (transformers 5.x иначе тянет hub-кернелы по сети);
  - вся генерация в главном потоке процесса (CLI-скрипт однопоточный — баг
    torch cp315 с неглавными потоками, STATUS.md баг №8, не задевает);
  - resume: уже предсказанные id пропускаются (прервали — продолжили).

Пример:
  python predict.py --adapter D:\LLM\data\lora-lab\adapters\qwen25_7b_v1\adapter `
      --predict-as ft --output D:\LLM\data\lora-lab\eval_out\predictions_ft.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT_CONFIG = HERE.parent / "training" / "configs" / "qlora_qwen25_7b_v1.yaml"


def load_config(path: Path) -> dict:
    import yaml
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_user_content(record: dict) -> str:
    """Alpaca-запись → пользовательский промпт (instruction + вход через пустую строку).

    Тот же формат, что в to_messages() train_lora.py — модель видела ровно это на обучении.
    """
    content = record["instruction"]
    if record.get("input"):
        content += "\n\n" + record["input"]
    return content


def load_done_ids(output_path: Path) -> set[str]:
    """id уже успешно предсказанных записей (resume)."""
    done: set[str] = set()
    if output_path.exists():
        with output_path.open(encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(obj.get("output", "")).strip():
                    done.add(str(obj.get("id")))
    return done


def make_record(rec_id: str, record: dict, text: str, meta: dict) -> dict:
    return {
        "id": rec_id,
        "input": build_user_content(record),
        "output": text,
        "_meta": meta,
    }


def generate_one(model, tokenizer, system_prompt: str, user_content: str,
                 max_new_tokens: int) -> str:
    """Одна генерация (greedy). Вызывается в главном потоке.

    transformers 5.27: apply_chat_template(return_tensors="pt") возвращает
    BatchEncoding (dict), а НЕ тензор — поэтому generate(**enc) и длина промпта
    из enc["input_ids"]. (В 4.x здесь был бы .to(device) на тензоре.)
    """
    import torch

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in enc.items()}
    prompt_len = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)


def load_model(args):
    """База (+адаптер) на одну GPU — тот же рецепт, что в server.py/load_model."""
    if not args.model_path:
        raise SystemExit("Пустой путь к модели: передайте --model-path или задайте "
                         "model.path в yaml-конфиге (args.model_path=None уходит на HF "
                         "с repo_id=None и падает с 401).")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    print(f"Загружаю {args.model_path} (4-bit NF4, cuda:0) ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, quantization_config=bnb_config,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Загружено за {time.time() - t0:.1f} с")

    adapter_loaded = False
    if args.adapter:
        from peft import PeftModel
        adapter_path = Path(args.adapter)
        if not (adapter_path / "adapter_config.json").exists():
            raise SystemExit(f"В {adapter_path} нет adapter_config.json — не каталог адаптера?")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        adapter_loaded = True
        print(f"Адаптер подключён: {adapter_path}")

    if adapter_loaded:
        # PeftModel НЕ имеет transformers-метода enable_adapters(): __getattr__ пробрасывает
        # его к базовой модели, где _hf_peft_config_loaded=False → «No adapter loaded».
        # Правильный API у peft-обёртки: disable_adapter_layers()/enable_adapter_layers().
        if args.predict_as == "base":
            model.disable_adapter_layers()
            print("Режим A/B: предсказываем БЕЗ адаптера (база)")
        else:
            model.enable_adapter_layers()
            print("Режим A/B: предсказываем С адаптером (fine-tuned)")

    return model, tokenizer, adapter_loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Инференс eval-датасета в predictions.jsonl")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="yaml обучения: берём system_prompt и путь к eval.jsonl")
    parser.add_argument("--model-path", default=None, help="иначе model.path из конфига")
    parser.add_argument("--adapter", default=None, help="каталог адаптера (…\\adapter)")
    parser.add_argument("--predict-as", choices=["ft", "base"], default="ft",
                        help="что предсказываем при загруженном адаптере (по умолчанию ft)")
    parser.add_argument("--dataset", default=None, help="иначе data.eval из конфига")
    parser.add_argument("--output", required=True, help="predictions.jsonl (резюме по id)")
    parser.add_argument("--system-prompt", default=None,
                        help="иначе data.system_prompt из конфига")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="проверить конфиг/датасет/resume и показать промпт — без модели")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    system_prompt = args.system_prompt or cfg["data"]["system_prompt"]
    dataset_path = Path(args.dataset or cfg["data"]["eval"])
    model_path = args.model_path or cfg["model"]["path"]
    output_path = Path(args.output)

    records = []
    with dataset_path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if args.limit:
        records = records[:args.limit]

    done_ids = load_done_ids(output_path)
    todo = [r for r in records if str(r.get("_meta", {}).get("id")) not in done_ids]
    print(f"Датасет: {dataset_path} ({len(records)} записей)")
    print(f"Resume: уже готово {len(done_ids)}, осталось {len(todo)}")

    if args.dry_run:
        if todo:
            sample = build_user_content(todo[0])
            print("\n--- DRY RUN: system + первый промпт (обрезан) ---")
            print(f"[system] {system_prompt}")
            print(f"[user] {sample[:800]}")
        else:
            print("Нечего предсказывать — все id уже готовы.")
        return

    if not todo:
        print("Нечего предсказывать — все id уже готовы.")
        return

    # путь к модели разрешён выше (аргумент ИЛИ yaml) — передаём его в load_model явно,
    # иначе load_model прочитает пустой args.model_path и уйдёт на HF с repo_id=None
    args.model_path = model_path
    model, tokenizer, adapter_loaded = load_model(args)
    meta = {
        "model": model_path,
        "predict_as": args.predict_as if adapter_loaded else "base-only",
        "adapter": str(args.adapter) if args.adapter else None,
        "max_new_tokens": args.max_new_tokens,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generated = 0
    t_start = time.time()
    with output_path.open("a", encoding="utf-8") as out:
        for i, record in enumerate(todo, 1):
            rec_id = str(record.get("_meta", {}).get("id", f"line-{i}"))
            t0 = time.time()
            text = generate_one(model, tokenizer, system_prompt,
                                build_user_content(record), args.max_new_tokens)
            out.write(json.dumps(make_record(rec_id, record, text, meta),
                                 ensure_ascii=False) + "\n")
            out.flush()
            generated += 1
            print(f"[{i}/{len(todo)}] id={rec_id}: {time.time() - t0:.1f} с", flush=True)

    elapsed = time.time() - t_start
    print("-" * 60)
    print(f"Готово: {generated} предсказаний за {elapsed / 60:.1f} мин "
          f"({elapsed / max(generated, 1):.1f} с/запись). Файл: {output_path}")


if __name__ == "__main__":
    main()