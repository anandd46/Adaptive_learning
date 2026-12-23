"""
RAG Context and Citation objects — Phase 7.

RAGContext is the strongly-typed internal structure passed from
the RAG service to the LLM prompt builder.

Citation is the structured source attribution returned to the API caller.

Design rules:
  - Citations must originate from actual retrieved document metadata.
  - Page numbers are included only when present.
  - Source URLs are included only when present.
  - No fabricated citations are ever returned.
  - context_sufficient=False must prevent LLM from claiming it found an answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.rag.retrieval import RetrievedChunk


# ─── Retrieval status ─────────────────────────────────────────────────────────

RAGRetrievalStatus = Literal[
    "sufficient",            # retrieved relevant context
    "insufficient_context",  # retrieved chunks but below threshold
    "no_results",            # vector store returned nothing
    "retrieval_failed",      # technical failure during retrieval
    "disabled",              # RAG not enabled for this request
]


# ─── Citation ─────────────────────────────────────────────────────────────────

@dataclass
class Citation:
    """
    Source attribution for a single retrieved chunk.

    All fields are derived from actual document metadata —
    never invented or inferred from LLM output.
    """
    citation_id: int                        # 1-indexed citation number
    document_id: str
    document_title: str
    chunk_id: str
    page_number: int | None = None
    section_title: str | None = None
    source_name: str | None = None
    source_url: str | None = None
    source_type: str | None = None
    relevance_score: float = 0.0

    def to_inline_ref(self) -> str:
        """
        Inline citation string for insertion into the LLM prompt.

        Example: "[1] Introduction to ML — Chapter 3, Page 42"
        """
        parts = [f"[{self.citation_id}] {self.document_title}"]
        if self.section_title:
            parts.append(f"— {self.section_title}")
        if self.page_number is not None:
            parts.append(f", Page {self.page_number}")
        return " ".join(parts)


# ─── RAGContext ───────────────────────────────────────────────────────────────

@dataclass
class RAGContext:
    """
    Strongly-typed output of the RAG retrieval pipeline.

    Passed from RAGService.retrieve() to the LLM prompt builder.

    Fields
    ------
    query             : The preprocessed query used for retrieval.
    retrieved_chunks  : Ordered list of retrieved chunks (highest similarity first).
    citations         : Structured citation objects (one per unique chunk).
    context_sufficient: True iff retrieved context meets the relevance threshold.
    retrieval_status  : Human-readable status string.
    max_relevance_score: Highest similarity score among returned chunks.
    """
    query: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    context_sufficient: bool = False
    retrieval_status: RAGRetrievalStatus = "no_results"
    max_relevance_score: float = 0.0

    @property
    def context_texts(self) -> list[str]:
        """Plain text of each chunk, for injection into LLM prompt."""
        return [c.text for c in self.retrieved_chunks]

    @property
    def is_empty(self) -> bool:
        return len(self.retrieved_chunks) == 0


# ─── Builder ──────────────────────────────────────────────────────────────────

def build_rag_context(
    query: str,
    chunks: list[RetrievedChunk],
    min_relevance: float = 0.70,
) -> RAGContext:
    """
    Build a RAGContext from retrieved chunks.

    Parameters
    ----------
    query         : The original student query.
    chunks        : Retrieved chunks from RetrievalEngine (already filtered by
                    the engine's min_relevance, but we verify here too).
    min_relevance : Threshold below which context is marked insufficient.

    Returns
    -------
    RAGContext with context_sufficient and retrieval_status set appropriately.
    """
    if not chunks:
        return RAGContext(
            query=query,
            context_sufficient=False,
            retrieval_status="no_results",
        )

    max_score = max(c.similarity_score for c in chunks)
    sufficient = max_score >= min_relevance

    # Build citations from unique chunks
    citations = _build_citations(chunks)

    return RAGContext(
        query=query,
        retrieved_chunks=chunks,
        citations=citations,
        context_sufficient=sufficient,
        retrieval_status="sufficient" if sufficient else "insufficient_context",
        max_relevance_score=max_score,
    )


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """
    Build ordered list of Citation objects from retrieved chunks.

    Each chunk generates one citation.  Citation IDs are 1-indexed.
    """
    citations: list[Citation] = []
    for i, chunk in enumerate(chunks, start=1):
        citations.append(
            Citation(
                citation_id=i,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                source_name=chunk.source_name,
                source_url=chunk.source_url,
                source_type=chunk.source_type,
                relevance_score=chunk.similarity_score,
            )
        )
    return citations
