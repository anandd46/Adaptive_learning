"""
Unit tests — RAG vector store (Phase 7).

Tests InMemoryVectorStore (full coverage, no ChromaDB dependency in unit tests).
ChromaDB is tested at integration level.

Tests:
  - upsert and count
  - search returns results
  - similarity ordering
  - min_similarity filtering
  - where metadata filtering
  - delete_document
  - batch upsert
  - empty store returns empty results
"""
import pytest
from app.rag.vector_store import InMemoryVectorStore, VectorSearchResult
from app.rag.embeddings import MockEmbeddingProvider


def _make_embedding(seed: str) -> list[float]:
    provider = MockEmbeddingProvider()
    return provider.embed(seed).embedding


class TestInMemoryVectorStore:
    def setup_method(self):
        self.store = InMemoryVectorStore()
        self.embed = MockEmbeddingProvider()

    def test_empty_store_count_zero(self):
        assert self.store.count() == 0

    def test_empty_store_search_returns_empty(self):
        qvec = self.embed.embed("what is machine learning").embedding
        results = self.store.search(qvec, top_k=5)
        assert results == []

    def test_upsert_increases_count(self):
        vec = _make_embedding("document text")
        self.store.upsert("chunk-1", "doc-1", "document text", vec)
        assert self.store.count() == 1

    def test_upsert_same_id_overwrites(self):
        vec = _make_embedding("original")
        self.store.upsert("chunk-1", "doc-1", "original", vec)
        vec2 = _make_embedding("updated")
        self.store.upsert("chunk-1", "doc-1", "updated", vec2)
        assert self.store.count() == 1

    def test_search_returns_result(self):
        vec = _make_embedding("machine learning tutorial")
        self.store.upsert("c1", "doc-1", "machine learning tutorial", vec)
        results = self.store.search(vec, top_k=5)
        assert len(results) == 1
        assert results[0].chunk_id == "c1"
        assert results[0].document_id == "doc-1"
        assert results[0].text == "machine learning tutorial"

    def test_search_respects_top_k(self):
        for i in range(10):
            vec = _make_embedding(f"document number {i}")
            self.store.upsert(f"c{i}", "doc-1", f"document number {i}", vec)
        qvec = _make_embedding("document number 5")
        results = self.store.search(qvec, top_k=3)
        assert len(results) <= 3

    def test_results_ordered_by_similarity_descending(self):
        for i in range(5):
            vec = _make_embedding(f"topic {i}")
            self.store.upsert(f"c{i}", "doc-1", f"topic {i}", vec)
        qvec = _make_embedding("topic 2")
        results = self.store.search(qvec, top_k=5)
        scores = [r.similarity_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_min_similarity_filters_low_scores(self):
        # Insert a chunk with a very different embedding
        vec = _make_embedding("completely unrelated xyz abc 123")
        self.store.upsert("unrelated", "doc-x", "unrelated text", vec)
        # Search with high threshold
        qvec = _make_embedding("machine learning deep neural networks")
        results = self.store.search(qvec, top_k=10, min_similarity=0.9999)
        # Only exact-match-level similarity should pass
        for r in results:
            assert r.similarity_score >= 0.9999

    def test_where_filter_by_document_id(self):
        for i in range(3):
            vec = _make_embedding(f"content for doc {i}")
            self.store.upsert(f"c{i}", f"doc-{i}", f"content for doc {i}", vec)

        qvec = _make_embedding("content")
        results = self.store.search(qvec, top_k=10, where={"document_id": "doc-1"})
        assert all(r.document_id == "doc-1" for r in results)

    def test_delete_document_removes_all_chunks(self):
        for i in range(3):
            vec = _make_embedding(f"chunk {i} of doc A")
            self.store.upsert(f"a{i}", "doc-A", f"chunk {i} of doc A", vec)
        # Add chunk for different doc
        vec = _make_embedding("other doc chunk")
        self.store.upsert("b0", "doc-B", "other doc chunk", vec)

        deleted = self.store.delete_document("doc-A")
        assert deleted == 3
        assert self.store.count() == 1  # doc-B remains

    def test_delete_nonexistent_document_returns_zero(self):
        deleted = self.store.delete_document("nonexistent-id")
        assert deleted == 0

    def test_batch_upsert(self):
        chunks = [
            {
                "chunk_id": f"chunk-{i}",
                "document_id": "batch-doc",
                "text": f"batch chunk {i}",
                "embedding": _make_embedding(f"batch chunk {i}"),
                "metadata": {"batch": True},
            }
            for i in range(5)
        ]
        self.store.upsert_batch(chunks)
        assert self.store.count() == 5

    def test_search_result_has_correct_fields(self):
        vec = _make_embedding("test content")
        self.store.upsert("cid-1", "did-1", "test content", vec, metadata={"page": 3})
        results = self.store.search(vec, top_k=1)
        assert len(results) == 1
        r = results[0]
        assert isinstance(r, VectorSearchResult)
        assert r.chunk_id == "cid-1"
        assert r.document_id == "did-1"
        assert r.text == "test content"
        assert 0.0 <= r.similarity_score <= 1.0
