"""
LLM Provider base — Protocol definition and shared value objects.

All concrete providers (Gemini, OpenAI, Ollama, Mock) must satisfy
the LLMProvider Protocol.  Application code depends only on this
interface — never on provider-specific SDKs directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


# ─── Value Objects ────────────────────────────────────────────────────────────

@dataclass
class ChatMessage:
    """A single message in a conversation (provider-agnostic)."""
    role: str   # "user" | "assistant" | "system"
    content: str


@dataclass
class LLMResponse:
    """
    Normalised response returned by every provider.

    Fields
    ------
    text          : Generated text content.
    provider      : Provider name ("google" | "openai" | "local" | "mock").
    model         : Model identifier used for this request.
    tokens_used   : Total tokens consumed (prompt + completion), if available.
    latency_ms    : Wall-clock latency in milliseconds, if measured.
    is_fallback   : True when a static fallback was returned instead of a
                    real LLM response.
    raw_metadata  : Any additional provider-specific data (never exposed
                    to students; used only for internal audit logging).
    """
    text: str
    provider: str
    model: str
    tokens_used: int | None = None
    latency_ms: float | None = None
    is_fallback: bool = False
    raw_metadata: dict[str, Any] = field(default_factory=dict)


# ─── Provider Protocol ────────────────────────────────────────────────────────

@runtime_checkable
class LLMProvider(Protocol):
    """
    Common interface for all LLM providers.

    Implementations must be async-safe and must not raise provider-specific
    exception types — they should catch internal SDK errors and re-raise as
    one of the application exception types defined in app.core.exceptions.
    """

    provider_name: str
    model_name: str

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """
        Send a conversation to the LLM and return a normalised response.

        Parameters
        ----------
        messages      : Ordered list of ChatMessage objects (role + content).
        temperature   : Sampling temperature override; None → use provider default.
        max_tokens    : Max output tokens override; None → use provider default.
        system_prompt : Optional system instruction prepended before messages.

        Returns
        -------
        LLMResponse with at minimum `text`, `provider`, `model` populated.

        Raises
        ------
        LLMUnavailableException  : Provider unavailable, timeout, or quota error.
        ValidationException      : Malformed response that cannot be parsed.
        """
        ...
