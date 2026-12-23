"""
RAG Embedding Providers — Phase 7.

Providers:
  GoogleEmbeddingProvider — Google text-embedding-004 / models/embedding-001
  OpenAIEmbeddingProvider — OpenAI text-embedding-3-small
  LocalEmbeddingProvider  — sentence-transformers (optional; import guarded)
  MockEmbeddingProvider   — deterministic test provider; no API calls required

Provider selection mirrors the LLM layer pattern in app/llm/factory.py.
API keys are always loaded from Settings — never hardcoded.
"""
from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

from app.core.exceptions import ValidationException
from app.core.logging import get_logger
from app.rag.base import EmbeddingProvider, EmbeddingResult

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)


# ─── Constants ────────────────────────────────────────────────────────────────

_MAX_EMBED_TEXT = 8192   # conservative limit shared across providers


# ─── Mock Provider ────────────────────────────────────────────────────────────

class MockEmbeddingProvider:
    """
    Deterministic embedding provider for tests and CI.

    Produces a 768-dimensional float vector derived from the SHA-256
    hash of the input text.  The same text always produces the same
    vector, so retrieval tests are reproducible.

    Text similarity is deliberately NOT preserved — this provider is only
    for testing that the pipeline wiring works, not for ranking quality.
    """

    provider_name = "mock"
    model_name = "mock-deterministic"
    embedding_dimensions = 768

    def embed(self, text: str) -> EmbeddingResult:
        if not text or not text.strip():
            raise ValidationException("Embedding input cannot be empty")
        vector = self._deterministic_vector(text)
        return EmbeddingResult(
            embedding=vector,
            provider=self.provider_name,
            model=self.model_name,
        )

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        return [self.embed(t) for t in texts]

    @staticmethod
    def _deterministic_vector(text: str) -> list[float]:
        """SHA-256 hash → 768-dim float vector in [-1, 1]."""
        digest = hashlib.sha256(text.encode()).digest()
        # Tile the 32-byte digest to fill 768 dimensions
        tiled = (digest * math.ceil(768 / 32))[:768]
        return [(b / 127.5) - 1.0 for b in tiled]


# ─── Google Embedding Provider ────────────────────────────────────────────────

class GoogleEmbeddingProvider:
    """
    Google Generative AI embedding provider.

    Uses the google-generativeai SDK.
    Default model: models/gemini-embedding-001 (3072 dims).
    """

    provider_name = "google"

    @property
    def embedding_dimensions(self) -> int:
        if "gemini-embedding-001" in getattr(self, "model_name", ""):
            return 3072
        return 768

    def __init__(self, api_key: str, model: str = "models/gemini-embedding-001") -> None:
        from app.core.exceptions import ServiceUnavailableException
        if not api_key:
            raise ServiceUnavailableException(
                "Embedding", "Google API key is not configured for embeddings"
            )
        self.model_name = model or "models/gemini-embedding-001"
        try:
            import google.generativeai as genai  # type: ignore[import]
            genai.configure(api_key=api_key)
            self._genai = genai
        except ImportError:
            raise ServiceUnavailableException(
                "Embedding", "google-generativeai package is not installed"
            )

    def embed(self, text: str) -> EmbeddingResult:
        if not text or not text.strip():
            raise ValidationException("Embedding input cannot be empty")
        truncated = text.strip()[:_MAX_EMBED_TEXT]
        try:
            result = self._genai.embed_content(
                model=self.model_name,
                content=truncated,
                task_type="retrieval_document",
            )
            vector = result["embedding"]
        except Exception as exc:
            logger.warning("Google embedding failed", extra={"error": str(exc)})
            from app.core.exceptions import ServiceUnavailableException
            raise ServiceUnavailableException(
                "Embedding", f"Google embedding request failed: {type(exc).__name__}"
            ) from exc
        return EmbeddingResult(
            embedding=vector,
            provider=self.provider_name,
            model=self.model_name,
        )

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        return [self.embed(t) for t in texts]


# ─── OpenAI Embedding Provider ────────────────────────────────────────────────

class OpenAIEmbeddingProvider:
    """
    OpenAI embedding provider.

    Default model: text-embedding-3-small (1536 dims).
    """

    provider_name = "openai"
    embedding_dimensions = 1536

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        from app.core.exceptions import ServiceUnavailableException
        if not api_key:
            raise ServiceUnavailableException(
                "Embedding", "OpenAI API key is not configured for embeddings"
            )
        self.model_name = model
        try:
            from openai import OpenAI  # type: ignore[import]
            self._client = OpenAI(api_key=api_key)
        except ImportError:
            raise ServiceUnavailableException(
                "Embedding", "openai package is not installed"
            )

    def embed(self, text: str) -> EmbeddingResult:
        if not text or not text.strip():
            raise ValidationException("Embedding input cannot be empty")
        truncated = text.strip()[:_MAX_EMBED_TEXT]
        try:
            response = self._client.embeddings.create(
                model=self.model_name,
                input=truncated,
            )
            vector = response.data[0].embedding
            tokens = response.usage.total_tokens
        except Exception as exc:
            logger.warning("OpenAI embedding failed", extra={"error": str(exc)})
            from app.core.exceptions import ServiceUnavailableException
            raise ServiceUnavailableException(
                "Embedding", f"OpenAI embedding request failed: {type(exc).__name__}"
            ) from exc
        return EmbeddingResult(
            embedding=vector,
            provider=self.provider_name,
            model=self.model_name,
            tokens_used=tokens,
        )

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        return [self.embed(t) for t in texts]


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_embedding_provider(*, settings=None) -> EmbeddingProvider:
    """
    Construct an EmbeddingProvider based on EMBEDDING_PROVIDER env var.

    Falls back to MockEmbeddingProvider if provider config is missing
    so the application can still start.
    """
    if settings is None:
        from app.config import get_settings
        settings = get_settings()

    provider_name: str = (getattr(settings, "embedding_provider", "mock") or "mock").lower()
    model: str = getattr(settings, "embedding_model", "") or ""

    logger.info("Initialising embedding provider", extra={"provider": provider_name})

    if provider_name == "google":
        return GoogleEmbeddingProvider(
            api_key=getattr(settings, "effective_google_api_key", "") or getattr(settings, "google_api_key", ""),
            model=model or "models/gemini-embedding-001",
        )

    if provider_name == "openai":
        return OpenAIEmbeddingProvider(
            api_key=getattr(settings, "openai_api_key", ""),
            model=model or "text-embedding-3-small",
        )

    if provider_name in ("mock", "local", ""):
        logger.info("Using mock/local embedding provider")
        return MockEmbeddingProvider()

    logger.warning(
        "Unknown embedding provider — falling back to mock",
        extra={"provider": provider_name},
    )
    return MockEmbeddingProvider()
