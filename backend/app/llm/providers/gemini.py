"""
Google Gemini provider implementation.

Uses google-generativeai SDK.  Converts ChatMessage list to Gemini's
contents format and normalises the response to LLMResponse.

API keys are loaded from Settings — never hardcoded here.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from app.core.exceptions import LLMUnavailableException, ValidationException
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMResponse

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)

_GEMINI_ROLE_MAP = {"user": "user", "assistant": "model", "system": "user"}


class GeminiProvider:
    """Google Gemini provider — satisfies LLMProvider Protocol."""

    provider_name = "google"

    def __init__(self, api_key: str, model: str, temperature: float, max_tokens: int, timeout: int) -> None:
        if not api_key:
            raise LLMUnavailableException("Google API key is not configured")
        self.model_name = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout
        try:
            import google.generativeai as genai  # type: ignore[import]
            genai.configure(api_key=api_key)
            self._genai = genai
            self._model_obj = genai.GenerativeModel(model_name=model)
        except ImportError:
            raise LLMUnavailableException("google-generativeai package is not installed")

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

        # Build contents list for Gemini
        contents: list[dict] = []
        if system_prompt:
            # Gemini doesn't have a native system role; prepend as first user turn
            contents.append({"role": "user", "parts": [{"text": f"[SYSTEM]\n{system_prompt}"}]})
            contents.append({"role": "model", "parts": [{"text": "Understood. I will follow these instructions."}]})

        for msg in messages:
            role = _GEMINI_ROLE_MAP.get(msg.role, "user")
            contents.append({"role": role, "parts": [{"text": msg.content}]})

        generation_config = {
            "temperature": temp,
            "max_output_tokens": tokens,
        }

        t0 = time.monotonic()
        try:
            response = self._model_obj.generate_content(
                contents,
                generation_config=generation_config,
            )
        except Exception as exc:
            logger.warning("Gemini generate_content failed", extra={"error": str(exc)})
            raise LLMUnavailableException(f"Gemini request failed: {type(exc).__name__}") from exc
        latency_ms = (time.monotonic() - t0) * 1000

        text = ""
        try:
            if hasattr(response, "candidates") and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, "content") and hasattr(candidate.content, "parts"):
                    text = "".join(getattr(p, "text", "") for p in candidate.content.parts if hasattr(p, "text"))
            if not text:
                text = response.text
        except Exception:
            text = ""

        if not text or not text.strip():
            raise ValidationException("Gemini returned an empty or blocked response")

        tokens_used: int | None = None
        try:
            usage = response.usage_metadata
            if usage:
                tokens_used = (usage.prompt_token_count or 0) + (usage.candidates_token_count or 0)
        except Exception:
            pass

        return LLMResponse(
            text=text.strip(),
            provider=self.provider_name,
            model=self.model_name,
            tokens_used=tokens_used,
            latency_ms=round(latency_ms, 1),
        )
