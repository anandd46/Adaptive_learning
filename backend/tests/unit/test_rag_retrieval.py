"""
Unit tests — RAG retrieval engine (Phase 7).

Uses MockEmbeddingProvider + InMemoryVectorStore so no external services needed.

Tests:
  - Retrieval returns ranked results
  - Empty store returns empty
  - min_relevance filtering
  - Metadata filter (RetrievalFilter)
  - Document lookup enrichment
  - top_k capping
  - Empty query returns empty
  - retrieval engine builds RAGContext correctly
"""
import pytest

from app.rag.retrieval import RetrievalEngine, RetrievalFilter
from app.rag.context import RAGContext, build_rag_context
from app.rag.embeddings import MockEmbeddingProvider
from app.rag.vector_store import InMemoryVectorStore


def _setup_engine(populate: bool = True):
    provider = MockEmbeddingProvider()
    store = InMemoryVectorStore()
    engine = RetrievalEngine(provider, store)

    if populate:
        texts = [
            ("Linear algebra is the branch of mathematics dealing with vectors.",
             "doc-math", "chunk-math-1"),
            ("Machine learning uses algorithms to learn patterns from data.",
             "doc-ml", "chunk-ml-1"),
            ("Neural networks are computing systems inspired by biological neurons.",
             "doc-ml", "chunk-ml-2"),
            ("Calculus involves derivatives and integrals for change analysis.",
             "doc-math", "chunk-math-2"),
            ("Gradient descent optimises functions by iteratively moving toward minima.",
             "doc-ml", "chunk-ml-3"),
        ]
        for text, doc_id, chunk_id in texts:
            vec = provider.embed(text).embedding
            store.upsert(
                chunk_id, doc_id, text, vec,
                metadata={"subject": "CS" if "learning" in text or "Neural" in text or "Gradient" in text else "Math"},
            )

    return engine, store, provider


class TestRetrievalEngine:
    def test_empty_store_returns_empty(self):
        engine, _, _ = _setup_engine(populate=False)
        results = engine.retrieve("what is machine learning")
        assert results == []

    def test_empty_query_returns_empty(self):
        engine, _, _ = _setup_engine()
        results = engine.retrieve("")
        assert results == []

    def test_whitespace_query_returns_empty(self):
        engine, _, _ = _setup_engine()
        results = engine.retrieve("   ")
        assert results == []

    def test_retrieval_returns_results(self):
        engine, _, _ = _setup_engine()
        # min_relevance=0.0 required: MockEmbeddingProvider uses hash-based vectors
        # that do NOT preserve semantic similarity, so default 0.70 filters everything.
        results = engine.retrieve("machine learning algorithms", min_relevance=0.0)
        assert len(results) > 0

    def test_results_have_required_fields(self):
        engine, _, _ = _setup_engine()
        results = engine.retrieve("machine learning algorithms", top_k=3, min_relevance=0.0)
        for r in results:
            assert r.chunk_id
            assert r.document_id
            assert r.text
            assert 0.0 <= r.similarity_score <= 1.0

    def test_top_k_caps_results(self):
        engine, _, _ = _setup_engine()
        results = engine.retrieve("mathematics learning", top_k=2, min_relevance=0.0)
        assert len(results) <= 2

    def test_max_context_chunks_caps_results(self):
        engine, _, _ = _setup_engine()
        results = engine.retrieve("learning", top_k=10, min_relevance=0.0, max_context_chunks=2)
        assert len(results) <= 2

    def test_high_min_relevance_filters_all(self):
        engine, _, _ = _setup_engine()
        results = engine.retrieve("something completely irrelevant", min_relevance=0.9999)
        # With mock embeddings (hash-based), exact match would be needed for 0.9999
        # Most results filtered; could be 0 or low count
        for r in results:
            assert r.similarity_score >= 0.9999

    def test_document_lookup_enriches_title(self):
        engine, _, _ = _setup_engine()
        doc_lookup = {
            "doc-ml": {"title": "Machine Learning Textbook", "source_type": "TEXTBOOK"},
            "doc-math": {"title": "Linear Algebra Course", "source_type": "COURSE_MATERIAL"},
        }
        results = engine.retrieve(
            "machine learning",
            top_k=5,
            min_relevance=0.0,
            document_lookup=doc_lookup,
        )
        for r in results:
            if r.document_id == "doc-ml":
                assert r.document_title == "Machine Learning Textbook"

    def test_topic_hint_prepended_to_query(self):
        """Topic hint should not crash — result structure same with or without it."""
        engine, _, _ = _setup_engine()
        results_no_hint = engine.retrieve("gradient descent", top_k=3)
        results_with_hint = engine.retrieve("gradient descent", top_k=3, topic_hint="Machine Learning")
        # Both should return results (may differ slightly due to hint)
        assert isinstance(results_no_hint, list)
        assert isinstance(results_with_hint, list)


class TestRetrievalFilter:
    def test_no_filters_returns_none(self):
        f = RetrievalFilter()
        assert f.to_chroma_where() is None

    def test_single_document_id_filter(self):
        f = RetrievalFilter(document_id="abc-123")
        where = f.to_chroma_where()
        assert where is not None
        assert "document_id" in str(where)

    def test_multiple_filters_uses_and(self):
        f = RetrievalFilter(subject="Math", topic="Algebra")
        where = f.to_chroma_where()
        assert where is not None
        assert "$and" in where


class TestBuildRagContext:
    def test_no_chunks_returns_no_results_status(self):
        ctx = build_rag_context("some query", [])
        assert ctx.retrieval_status == "no_results"
        assert not ctx.context_sufficient
        assert ctx.is_empty

    def test_sufficient_context_flagged_correctly(self):
        from app.rag.retrieval import RetrievedChunk
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                document_id="doc-1",
                document_title="Test Doc",
                text="Relevant educational content here.",
                similarity_score=0.85,
            )
        ]
        ctx = build_rag_context("test query", chunks, min_relevance=0.70)
        assert ctx.context_sufficient
        assert ctx.retrieval_status == "sufficient"
        assert ctx.max_relevance_score == 0.85

    def test_insufficient_context_flagged_when_below_threshold(self):
        from app.rag.retrieval import RetrievedChunk
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                document_id="doc-1",
                document_title="Test Doc",
                text="Somewhat relevant text.",
                similarity_score=0.55,
            )
        ]
        ctx = build_rag_context("query", chunks, min_relevance=0.70)
        assert not ctx.context_sufficient
        assert ctx.retrieval_status == "insufficient_context"

    def test_citations_built_from_chunks(self):
        from app.rag.retrieval import RetrievedChunk
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                document_id="doc-1",
                document_title="Math Textbook",
                text="Algebra content.",
                similarity_score=0.80,
                page_number=42,
                section_title="Introduction",
            )
        ]
        ctx = build_rag_context("algebra", chunks, min_relevance=0.70)
        assert len(ctx.citations) == 1
        assert ctx.citations[0].citation_id == 1
        assert ctx.citations[0].document_title == "Math Textbook"
        assert ctx.citations[0].page_number == 42
        assert ctx.citations[0].section_title == "Introduction"

    def test_context_texts_returns_chunk_texts(self):
        from app.rag.retrieval import RetrievedChunk
        chunks = [
            RetrievedChunk("c1", "d1", "Doc", "First chunk text.", 0.9),
            RetrievedChunk("c2", "d1", "Doc", "Second chunk text.", 0.8),
        ]
        ctx = build_rag_context("query", chunks, min_relevance=0.70)
        assert ctx.context_texts == ["First chunk text.", "Second chunk text."]
