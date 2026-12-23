"""
Unit tests — RAG embeddings (Phase 7).

Tests:
  - MockEmbeddingProvider: determinism, dimensionality, batch
  - Validation: empty input raises
  - EmbeddingResult dimensionality auto-computed
  - build_embedding_provider factory selects mock for "mock"/"local"
"""
import pytest

from app.rag.embeddings import MockEmbeddingProvider, build_embedding_provider
from app.rag.base import EmbeddingResult
from app.core.exceptions import ValidationException


class TestMockEmbeddingProvider:
    def setup_method(self):
        self.provider = MockEmbeddingProvider()

    def test_embed_returns_result(self):
        result = self.provider.embed("Hello world")
        assert isinstance(result, EmbeddingResult)

    def test_embedding_has_correct_dimensions(self):
        result = self.provider.embed("Test text")
        assert result.dimensions == 768
        assert len(result.embedding) == 768

    def test_deterministic_same_text(self):
        r1 = self.provider.embed("machine learning")
        r2 = self.provider.embed("machine learning")
        assert r1.embedding == r2.embedding

    def test_different_texts_different_vectors(self):
        r1 = self.provider.embed("machine learning")
        r2 = self.provider.embed("deep learning")
        assert r1.embedding != r2.embedding

    def test_embedding_values_in_range(self):
        result = self.provider.embed("Some text here")
        for v in result.embedding:
            assert -1.0 <= v <= 1.0

    def test_provider_name(self):
        assert self.provider.provider_name == "mock"

    def test_model_name(self):
        assert self.provider.model_name == "mock-deterministic"

    def test_empty_input_raises_validation_error(self):
        with pytest.raises(ValidationException):
            self.provider.embed("")

    def test_whitespace_only_raises_validation_error(self):
        with pytest.raises(ValidationException):
            self.provider.embed("   ")

    def test_batch_embed(self):
        texts = ["text one", "text two", "text three"]
        results = self.provider.embed_batch(texts)
        assert len(results) == 3
        for r in results:
            assert r.dimensions == 768

    def test_batch_empty_list(self):
        results = self.provider.embed_batch([])
        assert results == []


class TestEmbeddingResult:
    def test_dimensions_auto_computed(self):
        result = EmbeddingResult(
            embedding=[0.1] * 512,
            provider="test",
            model="test-model",
        )
        assert result.dimensions == 512

    def test_tokens_used_optional(self):
        result = EmbeddingResult(
            embedding=[0.0] * 256,
            provider="test",
            model="test-model",
        )
        assert result.tokens_used is None


class TestBuildEmbeddingProvider:
    def test_mock_provider_selected_for_mock(self):
        from unittest.mock import MagicMock
        settings = MagicMock()
        settings.embedding_provider = "mock"
        settings.embedding_model = ""
        provider = build_embedding_provider(settings=settings)
        assert isinstance(provider, MockEmbeddingProvider)

    def test_mock_provider_selected_for_local(self):
        from unittest.mock import MagicMock
        settings = MagicMock()
        settings.embedding_provider = "local"
        settings.embedding_model = ""
        provider = build_embedding_provider(settings=settings)
        assert isinstance(provider, MockEmbeddingProvider)

    def test_mock_provider_selected_for_empty(self):
        from unittest.mock import MagicMock
        settings = MagicMock()
        settings.embedding_provider = ""
        settings.embedding_model = ""
        provider = build_embedding_provider(settings=settings)
        assert isinstance(provider, MockEmbeddingProvider)

    def test_unknown_provider_falls_back_to_mock(self):
        from unittest.mock import MagicMock
        settings = MagicMock()
        settings.embedding_provider = "unknownXYZ"
        settings.embedding_model = ""
        provider = build_embedding_provider(settings=settings)
        assert isinstance(provider, MockEmbeddingProvider)
