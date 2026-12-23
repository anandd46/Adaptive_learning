"""
Provider factory — selects and constructs the correct LLMProvider
based on app configuration (LLM_PROVIDER env var).

Provider selection is centralised here; no other module should
contain `if provider == "google":` logic.
"""
from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.core.exceptions import LLMUnavailableException
from app.core.logging import get_logger
from app.llm.base import LLMProvider

logger = get_logger(__name__)


def build_provider(*, settings=None) -> LLMProvider:
    """
    Construct and return the configured LLMProvider.

    Reads `llm_provider` from settings.  Raises LLMUnavailableException
    for unsupported or misconfigured providers.

    The `settings` parameter allows callers (e.g., tests) to inject
    a custom Settings instance instead of using the cached singleton.
    """
    if settings is None:
        settings = get_settings()

    provider_name: str = (settings.llm_provider or "google").lower()

    logger.info("Initialising LLM provider", extra={"provider": provider_name})

    if provider_name == "google":
        from app.llm.providers.gemini import GeminiProvider
        api_key = settings.effective_google_api_key
        return GeminiProvider(
            api_key=api_key,
            model=settings.google_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    if provider_name == "openai":
        from app.llm.providers.openai_provider import OpenAIProvider
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    if provider_name == "local":
        from app.llm.providers.ollama import OllamaProvider
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    if provider_name == "mock":
        # Explicit mock — for unit tests / offline development ONLY.
        # Set LLM_PROVIDER=mock in environment to enable.
        # Never used as a silent runtime fallback.
        from app.llm.providers.mock import MockProvider
        logger.warning(
            "LLM_PROVIDER=mock: using MockProvider for offline/test mode. "
            "Real AI responses will NOT be generated."
        )
        return MockProvider(
            response_text=(
                "[MOCK PROVIDER — offline test mode] "
                "Set LLM_PROVIDER=google and GOOGLE_API_KEY to enable real AI responses."
            )
        )

    raise LLMUnavailableException(
        f"Unsupported LLM_PROVIDER: '{provider_name}'. "
        "Supported values: google, openai, local, mock"
    )
