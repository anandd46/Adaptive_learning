"""
OpenAI provider implementation.

Uses the openai SDK (>=1.13).  Converts ChatMessage list to OpenAI's
messages format and normalises the response.

API keys are loaded from Settings — never hardcoded here.
"""
from __future__ import annotations

import time

from app.core.exceptions import LLMUnavailableException, ValidationException
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMResponse

logger = get_logger(__name__)


class OpenAIProvider:
    """OpenAI provider — satisfies LLMProvider Protocol."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str, temperature: float, max_tokens: int, timeout: int) -> None:
        if not api_key:
            raise LLMUnavailableException("OpenAI API key is not configured")
        self.model_name = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout
        try:
            from openai import AsyncOpenAI  # type: ignore[import]
            self._client = AsyncOpenAI(api_key=api_key, timeout=float(timeout))
        except ImportError:
            raise LLMUnavailableException("openai package is not installed")

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        temp = temperature if temperature is not None else self._temperature
        tokens = max_tokens if max_tokens is not None else self._max_tokens

        oai_messages: list[dict] = []
        if system_prompt:
            oai_messages.append({"role": "system", "content": system_prompt})
        for msg in messages:
            oai_messages.append({"role": msg.role, "content": msg.content})

        t0 = time.monotonic()
        try:
            response = await self._client.chat.completions.create(
                model=self.model_name,
                messages=oai_messages,
                temperature=temp,
                max_tokens=tokens,
            )
        except Exception as exc:
            logger.warning("OpenAI chat.completions failed", extra={"error": str(exc)})
            raise LLMUnavailableException(f"OpenAI request failed: {type(exc).__name__}") from exc
        latency_ms = (time.monotonic() - t0) * 1000

        try:
            text = response.choices[0].message.content or ""
        except (IndexError, AttributeError):
            raise ValidationException("OpenAI returned an empty response")

        if not text.strip():
            raise ValidationException("OpenAI returned an empty response")

        tokens_used: int | None = None
        try:
            tokens_used = response.usage.total_tokens if response.usage else None
        except Exception:
            pass

        return LLMResponse(
            text=text.strip(),
            provider=self.provider_name,
            model=self.model_name,
            tokens_used=tokens_used,
            latency_ms=round(latency_ms, 1),
        )
