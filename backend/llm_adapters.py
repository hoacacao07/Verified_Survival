"""LLM adapters (SPEC 9.2). The model name comes only from LLM_MODEL; there is no default."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel

TIMEOUT_S = 30
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMReply:
    parsed: BaseModel | None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw_text: str = ""


class LLMAdapter(Protocol):
    model: str

    def generate(self, system: str, user: str, schema: type[BaseModel]) -> LLMReply: ...


def _parse(schema: type[BaseModel], payload: Any) -> BaseModel | None:
    try:
        if isinstance(payload, BaseModel):
            return schema.model_validate(payload.model_dump())
        if isinstance(payload, str):
            return schema.model_validate_json(payload)
        return schema.model_validate(payload)
    except Exception:  # noqa: BLE001 - any parse failure means an invalid reply
        return None


class GeminiAdapter:
    """Google Gemini through google-genai, JSON output constrained by the Pydantic schema."""

    def __init__(self, api_key: str, model: str, timeout_s: int = TIMEOUT_S):
        if not model:
            raise LLMError("LLM_MODEL is not set")
        from google import genai
        from google.genai import types

        self._types = types
        self.model = model
        self._client = genai.Client(api_key=api_key,
                                    http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self._temperature: float | None = 0.0

    def _config(self, system: str, schema: type[BaseModel]):
        kw = {"system_instruction": system, "response_mime_type": "application/json",
              "response_json_schema": schema.model_json_schema()}
        if self._temperature is not None:
            kw["temperature"] = self._temperature
        return self._types.GenerateContentConfig(**kw)

    def generate(self, system: str, user: str, schema: type[BaseModel]) -> LLMReply:
        from google.genai import errors

        t0 = time.perf_counter()
        last: Exception | None = None
        for attempt in range(2):  # one retry on 429 or 5xx
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=user, config=self._config(system, schema))
                break
            except errors.APIError as exc:
                last = exc
                code = getattr(exc, "code", None)
                msg = str(exc).lower()
                if code == 400 and "temperature" in msg and self._temperature is not None:
                    self._temperature = None  # model does not support temperature 0
                    continue
                if code in RETRY_STATUS and attempt == 0:
                    time.sleep(1.5)
                    continue
                raise LLMError(f"Gemini API error {code}") from exc
            except Exception as exc:  # network errors, timeouts
                last = exc
                if attempt == 0:
                    continue
                raise LLMError("Gemini request failed") from exc
        else:
            raise LLMError("Gemini request failed") from last
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        return LLMReply(parsed=_parse(schema, text),
                        input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                        output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                        latency_ms=(time.perf_counter() - t0) * 1000, raw_text=text)


@dataclass
class FakeAdapter:
    """Scripted adapter for offline tests.

    `script` holds one entry per call: a dict, JSON string, BaseModel, Exception (raised), or a
    callable (system, user, schema) -> any of those.
    """

    script: list[Any] = field(default_factory=list)
    model: str = "fake-model"
    calls: list[dict] = field(default_factory=list)

    def generate(self, system: str, user: str, schema: type[BaseModel]) -> LLMReply:
        self.calls.append({"system": system, "user": user, "schema": schema.__name__})
        if not self.script:
            raise LLMError("FakeAdapter script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Callable) and not isinstance(item, type):
            item = item(system, user, schema)
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(
            item.model_dump() if isinstance(item, BaseModel) else item)
        return LLMReply(parsed=_parse(schema, item), input_tokens=len(system + user) // 4,
                        output_tokens=len(text) // 4, latency_ms=1.0, raw_text=text)


def get_adapter() -> LLMAdapter:
    from backend.config import settings

    if not settings.llm_enabled:
        raise LLMError("No LLM key or model configured")
    if settings.llm_provider != "gemini":
        raise LLMError(f"Unsupported LLM_PROVIDER {settings.llm_provider}")
    return GeminiAdapter(settings.llm_api_key, settings.llm_model)
