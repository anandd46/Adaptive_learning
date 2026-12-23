"""
Retrieval engine — Phase 7 RAG Service.

Implements the full retrieval flow:
  Query preprocessing → Query embedding → Vector similarity search
  → Metadata filtering → Top-K candidates → Relevance threshold
  → Final context assembly

Configuration parameters (engineering defaults, NOT research-validated thresholds):
  RAG_TOP_K               = 5   — max candidates from vector search
  RAG_MIN_RELEVANCE_SCORE = 0.70 — minimum similarity score to include a chunk
  RAG_MAX_CONTEXT_CHUNKS  = 6   — max chunks passed to the LLM prompt

These values are configurable per request.  The defaults are starting points
for experimentation, not scientifically validated retrieval thresholds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger
from app.rag.base import EmbeddingProvider
from app.rag.vector_store import VectorSearchResult

logger = get_logger(__name__)

# ─── Defaults (engineering parameters, not research findings) ─────────────────
DEFAULT_TOP_K = 5
DEFAULT_MIN_RELEVANCE = 0.70
DEFAULT_MAX_CONTEXT_CHUNKS = 6


# ─── Metadata filter builder ──────────────────────────────────────────────────

@dataclass
class RetrievalFilter:
    """
    Optional metadata filters applied during vector search.

    All fields are optional.  Omitted fields are not used in filtering.
    """
    subject: str | None = None
    topic: str | None = None
    document_id: str | None = None
    source_type: str | None = None  # OFFICIAL|ACADEMIC|INSTRUCTOR|TEXTBOOK|COURSE_MATERIAL

    def to_chroma_where(self) -> dict[str, Any] | None:
        """Convert to ChromaDB `where` filter dict.  Returns None if no filters active."""
        conditions: list[dict[str, Any]] = []

        if self.document_id:
            conditions.append({"document_id": {"$eq": self.document_id}})
        if self.subject:
            conditions.append({"subject": {"$eq": self.subject}})
        if self.topic:
            conditions.append({"topic": {"$eq": self.topic}})
        if self.source_type:
            conditions.append({"source_type": {"$eq": self.source_type}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}


# ─── Retrieval result ─────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """
    A single chunk returned by retrieval, enriched with document metadata.
    """
    chunk_id: str
    document_id: str
    document_title: str
    text: str
    similarity_score: float
    page_number: int | None = None
    section_title: str | None = None
    source_name: str | None = None
    source_url: str | None = None
    source_type: str | None = None
    subject: str | None = None
    topic: str | None = None
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── Query preprocessor ───────────────────────────────────────────────────────

_STRIP_PATTERNS = re.compile(
    r"(please|can you|could you|help me|tell me|explain|what is|what are)\s+",
    re.IGNORECASE,
)


def preprocess_query(query: str, topic_hint: str | None = None) -> str:
    """
    Light preprocessing of a student query before embedding.

    - Strip filler phrases that add noise.
    - Optionally prepend topic context to improve retrieval specificity.
    - Truncate to a safe embedding limit.

    This is a heuristic preprocessing step, not a learnt component.
    """
    cleaned = query.strip()
    if not cleaned:
        return query

    # Prepend topic context if provided (helps semantic search)
    if topic_hint:
        cleaned = f"{topic_hint}: {cleaned}"

    # Truncate to embedding limit
    return cleaned[:2000]


# ─── Retrieval engine ─────────────────────────────────────────────────────────

class RetrievalEngine:
    """
    Semantic retrieval engine.

    Coordinates:
      1. Query preprocessing
      2. Query embedding
      3. Vector store search with optional metadata filter
      4. Relevance score filtering
      5. Context-limit capping

    The engine does NOT call the LLM.
    The engine does NOT modify mastery or recommendation data.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: Any,           # ChromaVectorStore | InMemoryVectorStore
    ) -> None:
        self._embedder = embedding_provider
        self._vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_relevance: float = DEFAULT_MIN_RELEVANCE,
        max_context_chunks: int = DEFAULT_MAX_CONTEXT_CHUNKS,
        metadata_filter: RetrievalFilter | None = None,
        topic_hint: str | None = None,
        document_lookup: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve relevant chunks for a query.

        Parameters
        ----------
        query             : Raw student query text.
        top_k             : Max candidates from vector search (before threshold).
        min_relevance     : Minimum similarity score threshold [0, 1].
        max_context_chunks: Hard cap on returned chunks (to control prompt length).
        metadata_filter   : Optional filter to restrict search scope.
        topic_hint        : Optional topic prepended to query for specificity.
        document_lookup   : dict mapping document_id → document metadata
                            (for enriching results).  If None, fields are empty.

        Returns
        -------
        List of RetrievedChunk sorted by similarity, capped at max_context_chunks.
        Empty list if no relevant results found.
        """
        if not query or not query.strip():
            logger.debug("Empty query passed to retrieval engine")
            return []

        # ── Step 1: Preprocess ────────────────────────────────
        processed_query = preprocess_query(query, topic_hint=topic_hint)

        # ── Step 2: Embed query ───────────────────────────────
        try:
            embed_result = self._embedder.embed(processed_query)
            query_embedding = embed_result.embedding
        except Exception as exc:
            logger.error("Query embedding failed", extra={"error": str(exc)})
            raise RuntimeError(f"Query embedding failed: {exc}") from exc

        # ── Step 3: Metadata filter ───────────────────────────
        where = None
        if metadata_filter:
            where = metadata_filter.to_chroma_where()

        # ── Step 4: Vector search ─────────────────────────────
        try:
            raw_results: list[VectorSearchResult] = self._vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                where=where,
                min_similarity=min_relevance,
            )
        except Exception as exc:
            logger.error("Vector store search failed", extra={"error": str(exc)})
            raise RuntimeError(f"Vector search failed: {exc}") from exc

        # ── Step 5: Enrich with document metadata ─────────────
        doc_lookup = document_lookup or {}
        results: list[RetrievedChunk] = []
        for r in raw_results:
            doc_meta = doc_lookup.get(r.document_id, {})
            chunk_meta = r.metadata
            results.append(
                RetrievedChunk(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    document_title=doc_meta.get("title", "Unknown Document"),
                    text=r.text,
                    similarity_score=r.similarity_score,
                    page_number=_safe_int(chunk_meta.get("page_number")),
                    section_title=chunk_meta.get("section_title") or None,
                    source_name=doc_meta.get("source_name") or None,
                    source_url=doc_meta.get("source_url") or None,
                    source_type=doc_meta.get("source_type") or chunk_meta.get("source_type") or None,
                    subject=doc_meta.get("subject") or chunk_meta.get("subject") or None,
                    topic=doc_meta.get("topic") or chunk_meta.get("topic") or None,
                    chunk_index=_safe_int(chunk_meta.get("chunk_index", 0)) or 0,
                    metadata=chunk_meta,
                )
            )

        # ── Step 6: Cap at max context chunks ─────────────────
        capped = results[:max_context_chunks]

        logger.info(
            "Retrieval complete",
            extra={
                "query_length": len(query),
                "candidates_before_filter": len(raw_results),
                "chunks_returned": len(capped),
                "max_score": capped[0].similarity_score if capped else 0.0,
            },
        )
        return capped


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _safe_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
