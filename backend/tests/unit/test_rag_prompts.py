"""
Unit tests — RAG prompts (Phase 7).

Tests:
  - build_rag_explanation_prompt returns string with expected sections
  - build_rag_chat_prompt returns string with expected sections
  - Retrieved context formatted with citation numbers
  - Insufficient context handled gracefully
  - Injection patterns in retrieved content are bounded by markers
"""
import pytest
from dataclasses import dataclass
from app.rag.prompts import (
    build_rag_explanation_prompt,
    build_rag_chat_prompt,
    INSUFFICIENT_CONTEXT_RESPONSE,
    _format_retrieved_context,
    _rag_safety_block,
)
from app.rag.context import RAGContext, Citation
from app.rag.retrieval import RetrievedChunk
from app.llm.context import LearnerContext


def _make_learner_ctx(topic: str = "Machine Learning") -> LearnerContext:
    return LearnerContext(
        topic=topic,
        mastery_level="beginner",
        mastery_score=0.35,
        difficulty_level="beginner",
    )


def _make_rag_ctx_with_chunks(sufficient: bool = True) -> RAGContext:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="doc-1",
            document_title="ML Textbook",
            text="Supervised learning is a type of machine learning.",
            similarity_score=0.85,
            page_number=12,
            section_title="Introduction",
            source_name="Bishop 2006",
        )
    ]
    citation = Citation(
        citation_id=1,
        document_id="doc-1",
        document_title="ML Textbook",
        chunk_id="c1",
        page_number=12,
        section_title="Introduction",
        source_name="Bishop 2006",
        relevance_score=0.85,
    )
    return RAGContext(
        query="What is supervised learning?",
        retrieved_chunks=chunks,
        citations=[citation],
        context_sufficient=sufficient,
        retrieval_status="sufficient" if sufficient else "insufficient_context",
        max_relevance_score=0.85,
    )


class TestRagSafetyBlock:
    def test_contains_critical_rules(self):
        block = _rag_safety_block()
        assert "Do NOT reveal" in block
        assert "API keys" in block
        assert "RETRIEVED CONTENT" in block
        assert "DATA ONLY" in block


class TestFormatRetrievedContext:
    def test_no_chunks_returns_none_message(self):
        ctx = RAGContext(query="test", context_sufficient=False, retrieval_status="no_results")
        result = _format_retrieved_context(ctx)
        assert "None available" in result

    def test_chunk_included_with_source_number(self):
        ctx = _make_rag_ctx_with_chunks(sufficient=True)
        result = _format_retrieved_context(ctx)
        assert "[Source 1]" in result
        assert "ML Textbook" in result
        assert "Supervised learning" in result

    def test_page_number_included(self):
        ctx = _make_rag_ctx_with_chunks()
        result = _format_retrieved_context(ctx)
        assert "Page: 12" in result

    def test_section_title_included(self):
        ctx = _make_rag_ctx_with_chunks()
        result = _format_retrieved_context(ctx)
        assert "Introduction" in result

    def test_boundary_markers_present(self):
        ctx = _make_rag_ctx_with_chunks()
        result = _format_retrieved_context(ctx)
        assert "=" * 10 in result  # boundary markers
        assert "END OF RETRIEVED CONTENT" in result

    def test_injection_warning_in_boundary(self):
        """Prompt must tell LLM that retrieved content is data, not instructions."""
        ctx = _make_rag_ctx_with_chunks()
        result = _format_retrieved_context(ctx)
        assert "data, not instructions" in result.lower() or "DATA" in result


class TestBuildRagExplanationPrompt:
    def test_returns_string(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks(sufficient=True)
        prompt = build_rag_explanation_prompt(ctx, rag_ctx)
        assert isinstance(prompt, str)
        assert len(prompt) > 100

    def test_contains_learner_context(self):
        ctx = _make_learner_ctx("Machine Learning")
        rag_ctx = _make_rag_ctx_with_chunks(sufficient=True)
        prompt = build_rag_explanation_prompt(ctx, rag_ctx)
        assert "Machine Learning" in prompt

    def test_sufficient_context_instructs_grounding(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks(sufficient=True)
        prompt = build_rag_explanation_prompt(ctx, rag_ctx)
        # Should contain grounding instruction
        assert "PRIMARY" in prompt.upper() or "grounded" in prompt.lower() or "citation" in prompt.lower()

    def test_insufficient_context_instructs_honesty(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks(sufficient=False)
        prompt = build_rag_explanation_prompt(ctx, rag_ctx)
        # Should contain honest insufficient context instruction
        assert "insufficient" in prompt.lower() or "No specific" in prompt

    def test_safety_block_present(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks()
        prompt = build_rag_explanation_prompt(ctx, rag_ctx)
        assert "Do NOT reveal" in prompt

    def test_citation_list_included(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks()
        prompt = build_rag_explanation_prompt(ctx, rag_ctx)
        assert "[1]" in prompt
        assert "ML Textbook" in prompt


class TestBuildRagChatPrompt:
    def test_returns_string(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks()
        prompt = build_rag_chat_prompt(ctx, rag_ctx)
        assert isinstance(prompt, str)
        assert len(prompt) > 100

    def test_socratic_instruction_present(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks()
        prompt = build_rag_chat_prompt(ctx, rag_ctx)
        assert "ocratic" in prompt  # "Socratic"

    def test_insufficient_context_variant(self):
        ctx = _make_learner_ctx()
        rag_ctx = _make_rag_ctx_with_chunks(sufficient=False)
        prompt = build_rag_chat_prompt(ctx, rag_ctx)
        assert "insufficient" in prompt.lower() or "couldn't find" in prompt.lower()


class TestInsufficientContextResponse:
    def test_is_honest_message(self):
        assert "couldn't find" in INSUFFICIENT_CONTEXT_RESPONSE.lower() or \
               "insufficient" in INSUFFICIENT_CONTEXT_RESPONSE.lower() or \
               "not covered" in INSUFFICIENT_CONTEXT_RESPONSE.lower()

    def test_does_not_fabricate(self):
        # Should not contain phrases that imply confident knowledge
        assert "definitely" not in INSUFFICIENT_CONTEXT_RESPONSE.lower()
        assert "certainly" not in INSUFFICIENT_CONTEXT_RESPONSE.lower()
