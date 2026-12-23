"""
Mock LLM provider — used in tests only.

Returns deterministic, configurable responses without network calls.
Never used in production.

Usage in tests:
    from app.llm.providers.mock import MockProvider
    provider = MockProvider(response_text="Test answer")
    # or raise an exception:
    provider = MockProvider(raise_exc=LLMUnavailableException("timeout"))
"""
from __future__ import annotations

from app.llm.base import ChatMessage, LLMResponse


class MockProvider:
    """
    Test-only mock provider — satisfies LLMProvider Protocol.

    By default returns a canned response.  Set `raise_exc` to simulate
    provider failures in error-path tests.
    """

    provider_name = "mock"
    model_name = "mock-model"

    def __init__(
        self,
        response_text: str = "This is a mock LLM response for testing.",
        raise_exc: Exception | None = None,
        tokens_used: int = 42,
        latency_ms: float = 10.0,
    ) -> None:
        self._response_text = response_text
        self._raise_exc = raise_exc
        self._tokens_used = tokens_used
        self._latency_ms = latency_ms
        self.call_count: int = 0
        self.last_messages: list[ChatMessage] = []
        self.last_system_prompt: str | None = None

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)
        self.last_system_prompt = system_prompt

        if self._raise_exc is not None:
            raise self._raise_exc

        return LLMResponse(
            text=self._response_text,
            provider=self.provider_name,
            model=self.model_name,
            tokens_used=self._tokens_used,
            latency_ms=self._latency_ms,
        )
