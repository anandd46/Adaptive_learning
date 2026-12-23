"""
Ollama local LLM provider implementation.

Uses httpx for direct REST calls to the Ollama /api/chat endpoint.
No vendor SDK required — httpx is already in requirements.txt.

Ollama must be running locally at OLLAMA_BASE_URL (default: http://localhost:11434).
"""
from __future__ import annotations

import time

from app.core.exceptions import LLMUnavailableException, ValidationException
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMResponse

logger = get_logger(__name__)


class OllamaProvider:
    """Ollama local provider — satisfies LLMProvider Protocol."""

    provider_name = "local"

    def __init__(self, base_url: str, model: str, temperature: float, max_tokens: int, timeout: int) -> None:
        self.model_name = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout
        try:
            import httpx  # type: ignore[import]
            self._httpx = httpx
        except ImportError:
            raise LLMUnavailableException("httpx package is not installed")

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

        ollama_messages: list[dict] = []
        if system_prompt:
            ollama_messages.append({"role": "system", "content": system_prompt})
        for msg in messages:
            ollama_messages.append({"role": msg.role, "content": msg.content})

        payload = {
            "model": self.model_name,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": tokens,
            },
        }

        t0 = time.monotonic()
        try:
            async with self._httpx.AsyncClient(timeout=float(self._timeout)) as client:
                resp = await client.post(
                    f"{self._base_url}/api/chat",
                    json=payload,
                )
            resp.raise_for_status()
        except self._httpx.TimeoutException as exc:
            raise LLMUnavailableException("Ollama request timed out") from exc
        except self._httpx.ConnectError as exc:
            raise LLMUnavailableException(f"Ollama not reachable at {self._base_url}") from exc
        except Exception as exc:
            logger.warning("Ollama request failed", extra={"error": str(exc)})
            raise LLMUnavailableException(f"Ollama request failed: {type(exc).__name__}") from exc
        latency_ms = (time.monotonic() - t0) * 1000

        try:
            data = resp.json()
            text = data["message"]["content"]
        except (KeyError, ValueError) as exc:
            raise ValidationException("Ollama returned a malformed response") from exc

        if not text or not text.strip():
            raise ValidationException("Ollama returned an empty response")

        return LLMResponse(
            text=text.strip(),
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=round(latency_ms, 1),
        )
