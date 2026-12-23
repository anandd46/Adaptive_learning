"""
Vector store abstraction — Phase 7 RAG Service.

Wraps ChromaDB.  The project's config already declares:
  VECTOR_STORE=chromadb
  CHROMA_PERSIST_DIR=./rag/chroma_db
  CHROMA_COLLECTION_PREFIX=alp

Design:
  - One ChromaDB collection per use-case (currently: "alp_documents").
  - Metadata fields stored alongside embeddings for filtering.
  - Similarity search returns results with distance-based scores.
  - Cosine distance from ChromaDB is converted to similarity: sim = 1 - dist.
  - Minimum relevance score is enforced here so retrieval is consistent.

No pgvector dependency is introduced — the project already has ChromaDB
in requirements.txt.  pgvector could be added in a future phase.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)

_COLLECTION_NAME = "alp_documents"


# ─── Value Objects ────────────────────────────────────────────────────────────

@dataclass
class VectorSearchResult:
    """A single result from a vector similarity search."""
    chunk_id: str           # ChromaDB document ID (== RAGChunk.id as str)
    document_id: str        # RAGDocument.id as str
    text: str
    similarity_score: float  # [0, 1]; higher is more similar
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── Vector Store ─────────────────────────────────────────────────────────────

class ChromaVectorStore:
    """
    ChromaDB vector store wrapper.

    Provides:
      upsert()    — add or update chunks with their embeddings
      search()    — semantic similarity search with optional metadata filter
      delete()    — remove all chunks for a document
      count()     — number of stored chunks
    """

    def __init__(self, persist_dir: str, collection_prefix: str = "alp") -> None:
        self._persist_dir = persist_dir
        self._collection_name = f"{collection_prefix}_documents"
        self._client = None
        self._collection = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        try:
            import chromadb  # type: ignore[import]
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._initialized = True
            logger.info(
                "ChromaDB initialized",
                extra={"persist_dir": self._persist_dir, "collection": self._collection_name},
            )
        except ImportError:
            raise RuntimeError(
                "chromadb is not installed. "
                "Ensure chromadb>=0.4.24 is in requirements.txt."
            )
        except Exception as exc:
            logger.error("ChromaDB initialization failed", extra={"error": str(exc)})
            raise RuntimeError(f"ChromaDB initialization failed: {exc}") from exc

    def upsert(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update a chunk in the vector store."""
        self._ensure_initialized()
        meta = {
            "document_id": document_id,
            **(metadata or {}),
        }
        # ChromaDB metadata values must be str/int/float/bool
        safe_meta = {k: _to_chroma_value(v) for k, v in meta.items()}
        try:
            self._collection.upsert(
                ids=[chunk_id],
                documents=[text],
                embeddings=[embedding],
                metadatas=[safe_meta],
            )
        except Exception as exc:
            logger.error(
                "ChromaDB upsert failed",
                extra={"chunk_id": chunk_id, "error": str(exc)},
            )
            raise

    def upsert_batch(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:
        """
        Batch upsert for efficiency.

        Each entry must have: chunk_id, document_id, text, embedding, metadata.
        """
        self._ensure_initialized()
        if not chunks:
            return
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        embeddings = [c["embedding"] for c in chunks]
        metadatas = [
            {
                "document_id": c["document_id"],
                **{k: _to_chroma_value(v) for k, v in (c.get("metadata") or {}).items()},
            }
            for c in chunks
        ]
        try:
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            logger.error("ChromaDB batch upsert failed", extra={"error": str(exc)})
            raise

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
        min_similarity: float = 0.0,
    ) -> list[VectorSearchResult]:
        """
        Semantic similarity search.

        Parameters
        ----------
        query_embedding : Embedding of the query text.
        top_k           : Maximum number of results to return before filtering.
        where           : Optional ChromaDB metadata filter (e.g. {"document_id": "..."}).
        min_similarity  : Minimum similarity score [0, 1].  Results below are dropped.

        Returns
        -------
        List of VectorSearchResult sorted by similarity (highest first).
        """
        self._ensure_initialized()
        count = self._collection.count()
        if count == 0:
            return []

        actual_top_k = min(top_k * 2, count)  # fetch extra for post-filter
        try:
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": actual_top_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                query_kwargs["where"] = where

            results = self._collection.query(**query_kwargs)
        except Exception as exc:
            logger.error("ChromaDB search failed", extra={"error": str(exc)})
            raise RuntimeError(f"Vector search failed: {exc}") from exc

        # Unpack ChromaDB nested lists
        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        dists_list = results.get("distances", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]

        output: list[VectorSearchResult] = []
        for cid, doc, dist, meta in zip(ids_list, docs_list, dists_list, metas_list):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity ∈ [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
            if similarity < min_similarity:
                continue
            output.append(
                VectorSearchResult(
                    chunk_id=cid,
                    document_id=str(meta.get("document_id", "")),
                    text=doc,
                    similarity_score=round(similarity, 4),
                    metadata={k: v for k, v in meta.items() if k != "document_id"},
                )
            )

        return sorted(output, key=lambda r: r.similarity_score, reverse=True)[:top_k]

    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks associated with a document_id.
        Returns the number of chunks deleted.
        """
        self._ensure_initialized()
        try:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids = existing.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            logger.error(
                "ChromaDB delete failed",
                extra={"document_id": document_id, "error": str(exc)},
            )
            raise

    def count(self) -> int:
        """Total number of chunks in the collection."""
        self._ensure_initialized()
        return self._collection.count()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _to_chroma_value(v: Any) -> str | int | float | bool:
    """Convert a metadata value to a ChromaDB-safe type."""
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


# ─── In-memory store for tests ────────────────────────────────────────────────

class InMemoryVectorStore:
    """
    Simple in-memory vector store for unit testing.

    Uses dot-product similarity (no normalization) — predictable for
    tests with MockEmbeddingProvider vectors.
    """

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    def upsert(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._store[chunk_id] = {
            "document_id": document_id,
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {},
        }

    def upsert_batch(self, chunks: list[dict[str, Any]]) -> None:
        for c in chunks:
            self.upsert(
                c["chunk_id"], c["document_id"],
                c["text"], c["embedding"],
                c.get("metadata"),
            )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
        min_similarity: float = 0.0,
    ) -> list[VectorSearchResult]:
        results: list[VectorSearchResult] = []
        for cid, entry in self._store.items():
            if where:
                match = all(
                    entry["metadata"].get(k) == v or entry.get("document_id") == v
                    for k, v in where.items()
                )
                if not match:
                    continue
            sim = _dot_product(query_embedding, entry["embedding"])
            if sim >= min_similarity:
                results.append(
                    VectorSearchResult(
                        chunk_id=cid,
                        document_id=entry["document_id"],
                        text=entry["text"],
                        similarity_score=round(sim, 4),
                        metadata=entry["metadata"],
                    )
                )
        return sorted(results, key=lambda r: r.similarity_score, reverse=True)[:top_k]

    def delete_document(self, document_id: str) -> int:
        to_del = [k for k, v in self._store.items() if v["document_id"] == document_id]
        for k in to_del:
            del self._store[k]
        return len(to_del)

    def count(self) -> int:
        return len(self._store)


def _dot_product(a: list[float], b: list[float]) -> float:
    """Normalised dot product — proxy for cosine similarity when vectors differ in magnitude."""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
