r"""
Wiring-тест server.py на мок-модели: проверяет HTTP-контур FastAPI
(эндпоинты, формат OpenAI-совместимых ответов, 404 на неизвестную модель,
400 на кривой запрос, 501 на stream=true) БЕЗ загрузки настоящей модели и без GPU.

Запуск:  python tests\test_server_wiring.py   (из каталога lora-call-protocol-lab)

Мок подменяет только три вещи: tokenizer.apply_chat_template/__call__/decode
и model.generate. Всё остальное — реальный код server.py.

МОКИ СОЗНАТЕЛЬНО БЕЗ torch: в этом окружении torch 2.14.1 cp315 роняет первую же
tensor-операцию в неглавном потоке (pytorch/pytorch#200779), а TestClient крутит
event loop не в главном потоке. Фейки повторяют только те атрибуты, которых
касается server.py: .to(), .shape, срез output[0, n:], .device у параметра.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src" / "serving"))

import server as srv  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"ПРОВАЛ: {name} {detail}"
    PASS += 1
    print(f"  ok: {name}")


class FakeArr:
    """Мини-тензор без torch: shape + срез [0, n:] (эмулирует output[0, prompt:])."""

    def __init__(self, rows: int, cols: int):
        self.shape = (rows, cols)

    def to(self, device):
        return self  # device игнорируем — считаем, что «перенос» удался

    def __getitem__(self, idx):
        row, col = idx
        assert row == 0
        if isinstance(col, slice):
            start = col.start or 0
        else:
            start = col
        return FakeArr(1, self.shape[1] - start)


class FakeParam:
    device = "cuda:0"


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        # достаточно «склеить» контент — нам важен контур, не шаблон
        return "\n".join(m.get("content", "") for m in messages)

    def __call__(self, text, return_tensors=None):
        n = max(1, len(text) // 10)
        return {"input_ids": FakeArr(1, n)}

    def decode(self, ids, skip_special_tokens=True):
        return ' {"summary": "мок-протокол", "decisions": []} '


class FakeModel:
    def __init__(self):
        self.calls = 0

    def parameters(self):
        yield FakeParam()

    def enable_adapter_layers(self):
        pass

    def disable_adapter_layers(self):
        pass

    def generate(self, **kwargs):
        self.calls += 1
        prompt_len = kwargs["input_ids"].shape[1]
        # [prompt..., generated...] — 5 «сгенерированных» токенов
        return FakeArr(1, prompt_len + 5)


def setup_state(adapter_loaded: bool = False):
    srv.ServerState.model = FakeModel()
    srv.ServerState.tokenizer = FakeTokenizer()
    srv.ServerState.adapter_loaded = adapter_loaded
    srv.ServerState.base_name = "test-base"
    srv.ServerState.ft_name = "test-ft"


def main() -> None:
    from fastapi.testclient import TestClient

    print("== test_server_wiring (мок-модель) ==")

    # ---- режим базы (адаптер не загружен) ----
    setup_state(adapter_loaded=False)
    app = srv.create_app()
    client = TestClient(app)

    r = client.get("/health")
    check("/health 200", r.status_code == 200 and r.json()["status"] == "ok")
    check("/health: модели", r.json()["models"] == ["test-base"])

    r = client.get("/v1/models")
    check("/v1/models: список", [m["id"] for m in r.json()["data"]] == ["test-base"])

    body = {"model": "auto", "messages": [{"role": "user", "content": "Расшифровка звонка"}],
            "max_tokens": 32}
    r = client.post("/v1/chat/completions", json=body)
    data = r.json()
    check("chat/completions: 200 + структура OpenAI",
          r.status_code == 200 and data["object"] == "chat.completion"
          and data["choices"][0]["message"]["role"] == "assistant")
    check("chat/completions: usage на месте",
          data["usage"]["prompt_tokens"] > 0 and data["usage"]["completion_tokens"] == 5)

    r = client.post("/v1/chat/completions", json={"model": "нет-такой", "messages": [{"role": "user", "content": "x"}]})
    check("неизвестная модель → 404", r.status_code == 404)

    r = client.post("/v1/chat/completions", json={"model": "auto"})
    check("без messages → 400", r.status_code == 400)

    # ---- stream=true: честно 501 (cp315-баг torch: генерация в фоне невозможна) ----
    r = client.post("/v1/chat/completions", json={**body, "stream": True})
    check("stream=true → 501 с объяснением",
          r.status_code == 501 and "200779" in r.json()["error"]["message"],
          r.text[:200])

    # ---- режим с адаптером: две модели, переключение под локом ----
    setup_state(adapter_loaded=True)
    app2 = srv.create_app()
    client2 = TestClient(app2)
    r = client2.get("/v1/models")
    check("с адаптером: две модели", [m["id"] for m in r.json()["data"]] == ["test-base", "test-ft"])

    r = client2.post("/v1/chat/completions", json={**body, "model": "test-ft"})
    check("запрос к ft-модели: 200", r.status_code == 200 and r.json()["model"] == "test-ft")
    r = client2.post("/v1/chat/completions", json={**body, "model": "test-base"})
    check("запрос к base: 200", r.status_code == 200 and r.json()["model"] == "test-base")

    print(f"\nВСЕ ТЕСТЫ ПРОЙДЕНЫ ({PASS} проверок)")


if __name__ == "__main__":
    main()