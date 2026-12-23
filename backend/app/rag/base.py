"""
RAG Provider base — Protocol and shared value objects.

All embedding providers (Google, OpenAI, local, mock) implement
the EmbeddingProvider Protocol.  RAG retrieval code depends only
on this interface — never on provider-specific SDKs directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


# ─── Value Objects ────────────────────────────────────────────────────────────

@dataclass
class EmbeddingResult:
    """
    Normalised embedding response from any provider.

    Fields
    ------
    embedding     : Floating-point vector (dimension depends on model).
    provider      : Provider name used.
    model         : Model identifier used.
    tokens_used   : Token count if available.
    """
    embedding: list[float]
    provider: str
    model: str
    tokens_used: int | None = None
    dimensions: int = field(init=False)

    def __post_init__(self) -> None:
        self.dimensions = len(self.embedding)


# ─── Provider Protocol ────────────────────────────────────────────────────────

@runtime_checkable
class EmbeddingProvider(Protocol):
    """
    Common interface for all embedding providers.

    Implementations must be idempotent — calling embed() with the same
    text must always return the same embedding when using deterministic
    models (required for reproducible testing).
    """

    provider_name: str
    model_name: str
    embedding_dimensions: int

    def embed(self, text: str) -> EmbeddingResult:
        """
        Generate a single embedding vector for the given text.

        Parameters
        ----------
        text : Input text to embed. Must be non-empty.

        Returns
        -------
        EmbeddingResult with the embedding vector populated.

        Raises
        ------
        EmbeddingUnavailableException : Provider unavailable or quota exceeded.
        ValidationException           : Empty or malformed input.
        """
        ...

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """
        Generate embeddings for a batch of texts.
        Default implementation calls embed() sequentially;
        providers may override for efficiency.
        """
        ...
