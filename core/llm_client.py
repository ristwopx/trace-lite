"""Один запрос к языковой модели через HTTP: OpenAI-совместимый API, Gemini или Anthropic.

Настройка через переменные окружения (или .streamlit/secrets.toml, Streamlit сам перенесёт их в окружение):
  LLM_PROVIDER  openai | gemini | anthropic      без него ассистент работает по шаблону
  LLM_API_KEY   ключ (или OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY)
  LLM_MODEL     модель, если нужна не та, что указана в DEFAULTS
  LLM_BASE_URL  адрес другого OpenAI-совместимого сервиса, например https://openrouter.ai/api/v1
  LLM_TIMEOUT, LLM_RETRIES, LLM_MAX_CALLS        секунды, повторы, лимит обращений на одну сессию
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import quote, urlparse

import requests

Message = dict[str, str]                      # {"role": "user" | "assistant", "content": "..."}
DEFAULTS: dict[str, tuple[str, str]] = {      # провайдер -> (адрес, недорогая модель)
    "openai": ("https://api.openai.com/v1", "gpt-6-luna"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "gemini-3.5-flash-lite"),
    "anthropic": ("https://api.anthropic.com/v1", "claude-haiku-5-5"),
}
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
MAX_TOKENS = 4000


class LLMError(Exception):
    """Текст ошибки безопасно показывать пользователю: в нём нет ключа и тела ответа."""


@dataclass(frozen=True)
class ProviderConfig:
    provider: str = ""
    api_key: str = field(default="", repr=False)      # ключ не попадёт в логи и traceback
    model: str = ""
    base_url: str = ""
    timeout: float = 40
    retries: int = 2
    max_calls: int = 30
    problem: str = "ключ API не задан"

    @property
    def ready(self) -> bool:
        return not self.problem

    @property
    def label(self) -> str:
        return f"{self.provider} / {self.model}"


def _number(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(float(env.get(name, "")))))
    except (ValueError, OverflowError):
        return default


def load_config(env: Mapping[str, str] | None = None) -> ProviderConfig:
    env = os.environ if env is None else env
    provider = env.get("LLM_PROVIDER", "").strip().lower()
    if not provider:
        return ProviderConfig(problem="провайдер ИИ не выбран")
    if provider not in DEFAULTS:
        return ProviderConfig(problem="неизвестный провайдер в LLM_PROVIDER")
    url, model = DEFAULTS[provider]
    url = (env.get("LLM_BASE_URL", "").strip() or url).rstrip("/")
    key = env.get("LLM_API_KEY", "").strip() or env.get(f"{provider.upper()}_API_KEY", "").strip()
    host = urlparse(url)
    problem = ""
    if not key:
        problem = "ключ API не задан"
    elif host.scheme != "https" and host.hostname not in ("localhost", "127.0.0.1"):
        problem = "адрес LLM_BASE_URL должен начинаться с https://"
    return ProviderConfig(provider, key, env.get("LLM_MODEL", "").strip() or model, url,
                          _number(env, "LLM_TIMEOUT", 40, 1, 120), _number(env, "LLM_RETRIES", 2, 0, 5),
                          _number(env, "LLM_MAX_CALLS", 30, 0, 10_000), problem)


def _request(system: str, messages: list[Message], c: ProviderConfig) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Адрес, заголовки и тело. Температуру не передаём: новые модели её не принимают."""
    if c.provider == "anthropic":
        return (f"{c.base_url}/messages", {"x-api-key": c.api_key, "anthropic-version": "2023-06-01"},
                {"model": c.model, "max_tokens": MAX_TOKENS, "system": system, "messages": messages})
    if c.provider == "gemini":
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages]
        options: dict[str, Any] = {"responseMimeType": "application/json"}
        if re.match(r"gemini-[3-9]", c.model):      # короткой справке долгие рассуждения не нужны
            options["thinkingConfig"] = {"thinkingLevel": "low"}
        return (f"{c.base_url}/models/{quote(c.model, safe='')}:generateContent", {"x-goog-api-key": c.api_key},
                {"system_instruction": {"parts": [{"text": system}]}, "contents": contents, "generationConfig": options})
    return (f"{c.base_url}/chat/completions", {"Authorization": f"Bearer {c.api_key}"},
            {"model": c.model, "messages": [{"role": "system", "content": system}, *messages]})


def _text(provider: str, data: dict[str, Any]) -> str:
    if provider == "anthropic":
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
    if provider == "gemini":
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"] if not p.get("thought"))
    return data["choices"][0]["message"]["content"] or ""


def complete(system: str, messages: list[Message], config: ProviderConfig) -> str:
    """Возвращает текст модели или бросает LLMError. Временные сбои повторяет с паузой."""
    if not config.ready:
        raise LLMError(config.problem)
    url, headers, body = _request(system, messages, config)
    problem = "провайдер ИИ недоступен"
    for attempt in range(config.retries + 1):
        wait = min(2 ** attempt, 8)
        try:
            # Без перенаправлений: иначе ключ мог бы уйти на другой адрес.
            r = requests.post(url, headers=headers, json=body, timeout=(5, config.timeout), allow_redirects=False)
        except requests.ConnectTimeout:
            problem = "нет связи с провайдером ИИ"
        except requests.Timeout:      # повтор заставил бы ждать ещё столько же
            raise LLMError("провайдер ИИ не ответил вовремя, можно увеличить LLM_TIMEOUT") from None
        except requests.RequestException:
            problem = "нет связи с провайдером ИИ"
        else:
            if r.status_code == 200:
                try:
                    text = _text(config.provider, r.json()).strip()
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    raise LLMError("провайдер ИИ прислал неожиданный ответ") from None
                if not text:
                    raise LLMError("модель прислала пустой ответ")
                return text
            if r.status_code == 400 and body.get("generationConfig", {}).pop("thinkingConfig", None):
                problem, wait = "провайдер ИИ отклонил запрос (код 400)", 0      # модель не знает эту настройку, пробуем без неё
            elif r.status_code not in RETRY_STATUS:
                raise LLMError({401: "провайдер ИИ не принял ключ", 403: "ключ не даёт доступа к этой модели",
                                404: "модель не найдена, проверьте LLM_MODEL"}.get(
                                    r.status_code, f"провайдер ИИ отклонил запрос (код {r.status_code})"))
            else:
                problem = "превышен лимит запросов к ИИ" if r.status_code == 429 else "провайдер ИИ временно недоступен"
                try:
                    wait = max(0, min(8, float(r.headers.get("Retry-After", wait))))
                except ValueError:
                    pass
        if attempt < config.retries:
            time.sleep(wait)
    raise LLMError(problem)
