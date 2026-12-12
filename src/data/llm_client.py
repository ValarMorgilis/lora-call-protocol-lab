"""
Провайдер-агностичный клиент для LLM API.

Единый интерфейс `generate(system, user) -> str` над провайдерами:
  - local    (локальный llama.cpp / любой OpenAI-совместимый сервер):
             ключ LOCAL_API_KEY (любой), база LOCAL_API_BASE, модель LOCAL_MODEL;
             по умолчанию — http://192.168.1.155:8080/v1, qwen4-35b-a3b-q5
             (thinking отключён через chat_template_kwargs — иначе reasoning-токены
             съедают max_tokens и content приходит пустым);
  - anthropic (Claude): ключ ANTHROPIC_API_KEY,      модель ANTHROPIC_MODEL
  - openai    (GPT):    ключ OPENAI_API_KEY,         модель OPENAI_MODEL
  - google    (Gemini): ключ GEMINI_API_KEY,         модель GEMINI_MODEL

Выбор провайдера:
  - явно:   get_client(provider="local")
  - авто:   get_client() — первый провайдер, чей ключ/сервер доступен
            (порядок приоритета: anthropic > openai > google > local;
             локальный сервер считается «доступным», если отвечает /v1/models)

Модели задаются переменными окружения; дефолты подобраны консервативно —
перед первым реальным прогоном проверьте актуальные имена моделей в
кабинете провайдера и при необходимости экспортируйте свои значения.

Повторы: 429/5xx/сетевые ошибки — до 4 попыток с экспоненциальной задержкой.
Зависимости: только `requests` (pip install requests).
"""

from __future__ import annotations

import os
import time
from typing import Optional

import requests

DEFAULT_TIMEOUT = 120  # сек; длинные генерации протоколов могут думать
MAX_ATTEMPTS = 4
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Ошибка вызова провайдера (исчерпаны повторы или невалидный ответ)."""


class BaseClient:
    """Базовый интерфейс: одна реализация generate() на провайдера."""

    provider: str = "base"

    def __init__(self, model: Optional[str] = None):
        self.model = model or self._default_model()

    def _default_model(self) -> str:
        raise NotImplementedError

    def generate(self, system: str, user: str) -> str:
        """Сгенерировать ответ на (system, user). Возвращает текст."""
        raise NotImplementedError

    # ---- общий механизм повторов ----
    def _request_with_retries(self, do_request) -> requests.Response:
        last_error: Optional[Exception] = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = do_request()
                if response.status_code in RETRYABLE_STATUS:
                    raise requests.exceptions.HTTPError(
                        f"HTTP {response.status_code}: {response.text[:300]}"
                    )
                response.raise_for_status()
                return response
            except (requests.exceptions.RequestException,) as e:
                last_error = e
                retryable = isinstance(e, requests.exceptions.HTTPError) and any(
                    str(s) in str(e) for s in RETRYABLE_STATUS
                )
                if not retryable and isinstance(e, requests.exceptions.HTTPError):
                    raise LLMError(f"Неповторяемая ошибка API: {e}") from e
                if attempt < MAX_ATTEMPTS:
                    delay = 2 ** attempt  # 2, 4, 8 сек
                    print(f"  [llm_client] попытка {attempt} не удалась ({e}); "
                          f"повтор через {delay} с")
                    time.sleep(delay)
        raise LLMError(f"Исчерпаны попытки ({MAX_ATTEMPTS}): {last_error}")


class AnthropicClient(BaseClient):
    provider = "anthropic"
    URL = "https://api.anthropic.com/v1/messages"

    def _default_model(self) -> str:
        return os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")

    def generate(self, system: str, user: str) -> str:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY не задан")

        def do_request() -> requests.Response:
            return requests.post(
                self.URL,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": 4096,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
                timeout=DEFAULT_TIMEOUT,
            )

        data = self._request_with_retries(do_request).json()
        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if not text:
            raise LLMError(f"Пустой ответ Anthropic: {data}")
        return text


class OpenAIClient(BaseClient):
    provider = "openai"
    URL = "https://api.openai.com/v1/chat/completions"

    def _default_model(self) -> str:
        return os.environ.get("OPENAI_MODEL", "gpt-5-mini")

    def generate(self, system: str, user: str) -> str:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise LLMError("OPENAI_API_KEY не задан")

        def do_request() -> requests.Response:
            return requests.post(
                self.URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=DEFAULT_TIMEOUT,
            )

        data = self._request_with_retries(do_request).json()
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неожиданный формат ответа OpenAI: {data}") from e
        if not text:
            raise LLMError("Пустой ответ OpenAI")
        return text


class GeminiClient(BaseClient):
    """Google Gemini (включая Gemini 4 Argon, когда появится ключ).

    Ключ: GEMINI_API_KEY. Модель: GEMINI_MODEL (по умолчанию gemini-4-argon —
    уточните актуальное имя в AI Studio / Gemini API docs).
    """

    provider = "google"
    URL_TEMPLATE = (
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )

    def _default_model(self) -> str:
        return os.environ.get("GEMINI_MODEL", "gemini-4-argon")

    def generate(self, system: str, user: str) -> str:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise LLMError("GEMINI_API_KEY не задан")

        url = self.URL_TEMPLATE.format(model=self.model)

        def do_request() -> requests.Response:
            return requests.post(
                url,
                params={"key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {"maxOutputTokens": 4096},
                },
                timeout=DEFAULT_TIMEOUT,
            )

        data = self._request_with_retries(do_request).json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неожиданный формат ответа Gemini: {data}") from e
        if not text:
            raise LLMError("Пустой ответ Gemini")
        return text


class LocalOpenAICompatClient(BaseClient):
    """Локальный OpenAI-совместимый сервер (llama.cpp server и подобные).

    Настройки (переменные окружения, все с дефолтами под текущий стенд):
      LOCAL_API_BASE — база API (по умолчанию http://192.168.1.155:8080/v1)
      LOCAL_API_KEY  — ключ (сервер принимает любой; по умолчанию "0123456")
      LOCAL_MODEL    — имя модели (по умолчанию qwen4-35b-a3b-q5)
      LOCAL_MAX_TOKENS — потолок ответа (по умолчанию 4096)

    Thinking-модели (Qwen3/4-гибриды): без chat_template_kwargs {"enable_thinking":
    false} reasoning-токены съедают max_tokens и content приходит пустым.
    Отключить обратно можно переменной LOCAL_ENABLE_THINKING=1.
    """

    provider = "local"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None,
                 max_tokens: Optional[int] = None):
        super().__init__(model)
        self.base_url = (base_url or os.environ.get("LOCAL_API_BASE")
                         or "http://192.168.1.155:8080/v1").rstrip("/")
        self.api_key = os.environ.get("LOCAL_API_KEY", "0123456")
        self.max_tokens = int(max_tokens or os.environ.get("LOCAL_MAX_TOKENS", 4096))

    def _default_model(self) -> str:
        return os.environ.get("LOCAL_MODEL", "qwen4-35b-a3b-q5")

    def generate(self, system: str, user: str) -> str:
        def do_request() -> requests.Response:
            payload = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if os.environ.get("LOCAL_ENABLE_THINKING", "0") != "1":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            return requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "content-type": "application/json",
                },
                json=payload,
                timeout=DEFAULT_TIMEOUT,
            )

        data = self._request_with_retries(do_request).json()
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неожиданный формат ответа {self.base_url}: {data}") from e
        text = message.get("content") or ""
        if not text.strip():
            # типичная причина у thinking-моделей: reasoning съел max_tokens
            hint = ""
            if message.get("reasoning_content"):
                hint = (" (модель думает и reasoning-токены съели max_tokens — "
                        "проверь chat_template_kwargs/LOCAL_ENABLE_THINKING)")
            raise LLMError(f"Пустой content от {self.base_url}{hint}")
        return text


_CLIENTS = {
    "anthropic": AnthropicClient,
    "openai": OpenAIClient,
    "google": GeminiClient,
    "local": LocalOpenAICompatClient,
}

# Порядок автовыбора при отсутствии явного провайдера
_AUTO_PRIORITY = ["anthropic", "openai", "google", "local"]

_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}


def available_providers() -> list[str]:
    """Провайдеры, доступные прямо сейчас: облачные — по наличию ключа,
    локальный — по ответу его /v1/models (короткий таймаут, ошибки молча игнорируем)."""
    available = [p for p in _AUTO_PRIORITY if p != "local" and os.environ.get(_KEY_ENV[p])]
    try:
        base = os.environ.get("LOCAL_API_BASE", "http://192.168.1.155:8080/v1").rstrip("/")
        requests.get(f"{base}/models", timeout=3)
        available.append("local")
    except requests.RequestException:
        pass
    return available


def get_client(provider: Optional[str] = None, model: Optional[str] = None) -> BaseClient:
    """Фабрика клиентов.

    provider: 'anthropic' | 'openai' | 'google' | None (авто по наличию ключа).
    model: явное имя модели; иначе из соответствующей переменной окружения.
    """
    if provider is None:
        available = available_providers()
        if not available:
            raise LLMError(
                "Ни один провайдер не доступен. Задайте ANTHROPIC_API_KEY, OPENAI_API_KEY "
                "или GEMINI_API_KEY — либо поднимите локальный сервер (LOCAL_API_BASE, "
                "по умолчанию http://192.168.1.155:8080/v1)."
            )
        provider = available[0]

    if provider not in _CLIENTS:
        raise LLMError(f"Неизвестный провайдер: {provider}. Ожидается: {list(_CLIENTS)}")

    return _CLIENTS[provider](model=model)


if __name__ == "__main__":
    # Быстрая самопроверка: какие провайдеры доступны и какая модель выбрана
    print("Доступные провайдеры (есть ключ):", available_providers() or "нет")
    try:
        client = get_client()
        print(f"Будет использован: {client.provider} / {client.model}")
    except LLMError as e:
        print(f"Ошибка: {e}")