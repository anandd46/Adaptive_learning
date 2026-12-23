"""
Unit tests for LLM prompt builders — Phase 6.

Tests:
  - Correct system prompt type returned (str)
  - System prompt includes learner context data
  - Hint level instruction is included
  - Quiz prompt includes question count and difficulty
  - All prompts include safety instructions
  - Student input section separator is present
"""
import pytest

from app.llm.context import LearnerContext
from app.llm.prompts import (
    build_explanation_system_prompt,
    build_feedback_system_prompt,
    build_hint_system_prompt,
    build_quiz_generation_system_prompt,
    build_study_plan_assistance_system_prompt,
    build_summary_system_prompt,
    build_tutor_chat_system_prompt,
)


def _make_ctx(**kwargs) -> LearnerContext:
    base = {
        "topic": "Recursion",
        "mastery_level": "beginner",
        "mastery_score": 0.25,
        "recent_accuracy": 0.40,
        "difficulty_level": "beginner",
        "gap_severity": None,
        "previous_mistakes": [],
        "weak_concepts": [],
    }
    base.update(kwargs)
    return LearnerContext(**base)


# ─── build_tutor_chat_system_prompt ──────────────────────────────────────────

class TestTutorChatPrompt:
    def test_returns_string(self):
        ctx = _make_ctx()
        prompt = build_tutor_chat_system_prompt(ctx)
        assert isinstance(prompt, str)

    def test_includes_safety_instructions(self):
        ctx = _make_ctx()
        prompt = build_tutor_chat_system_prompt(ctx)
        assert "SAFETY RULES" in prompt
        assert "never reveal" in prompt.lower() or "Never reveal" in prompt

    def test_includes_topic(self):
        ctx = _make_ctx(topic="Binary Search")
        prompt = build_tutor_chat_system_prompt(ctx)
        assert "Binary Search" in prompt

    def test_includes_mastery_level(self):
        ctx = _make_ctx(mastery_level="advanced")
        prompt = build_tutor_chat_system_prompt(ctx)
        assert "advanced" in prompt

    def test_includes_student_input_separator(self):
        ctx = _make_ctx()
        prompt = build_tutor_chat_system_prompt(ctx)
        assert "STUDENT INPUT" in prompt

    def test_beginner_style_note(self):
        ctx = _make_ctx(mastery_level="beginner")
        prompt = build_tutor_chat_system_prompt(ctx)
        assert "beginner" in prompt.lower() or "simple" in prompt.lower()


# ─── build_explanation_system_prompt ─────────────────────────────────────────

class TestExplanationPrompt:
    def test_returns_string(self):
        ctx = _make_ctx()
        assert isinstance(build_explanation_system_prompt(ctx), str)

    def test_includes_topic(self):
        ctx = _make_ctx(topic="Linked Lists")
        prompt = build_explanation_system_prompt(ctx)
        assert "Linked Lists" in prompt

    def test_beginner_depth(self):
        ctx = _make_ctx(mastery_level="beginner")
        prompt = build_explanation_system_prompt(ctx)
        # Beginner instruction should reference simple language or analogy
        assert "analogy" in prompt.lower() or "simple" in prompt.lower() or "intuitive" in prompt.lower()

    def test_advanced_depth(self):
        ctx = _make_ctx(mastery_level="advanced")
        prompt = build_explanation_system_prompt(ctx)
        assert "edge case" in prompt.lower() or "technical" in prompt.lower()

    def test_output_format_specified(self):
        ctx = _make_ctx()
        prompt = build_explanation_system_prompt(ctx)
        assert "Core Concept" in prompt or "Explanation" in prompt

    def test_safety_included(self):
        ctx = _make_ctx()
        prompt = build_explanation_system_prompt(ctx)
        assert "SAFETY RULES" in prompt


# ─── build_hint_system_prompt ─────────────────────────────────────────────────

class TestHintPrompt:
    @pytest.mark.parametrize("level,expected_keyword", [
        (1, "conceptual"),
        (2, "clue"),
        (3, "guidance"),
        (4, "near"),
    ])
    def test_hint_level_instruction(self, level, expected_keyword):
        ctx = _make_ctx()
        prompt = build_hint_system_prompt(ctx, level)
        assert expected_keyword.lower() in prompt.lower()

    def test_hint_level_in_prompt(self):
        ctx = _make_ctx()
        prompt = build_hint_system_prompt(ctx, 3)
        assert "3" in prompt

    def test_safety_included(self):
        ctx = _make_ctx()
        prompt = build_hint_system_prompt(ctx, 1)
        assert "SAFETY RULES" in prompt

    def test_does_not_reveal_answer_instruction(self):
        ctx = _make_ctx()
        prompt = build_hint_system_prompt(ctx, 1)
        assert "NOT reveal the complete answer" in prompt


# ─── build_quiz_generation_system_prompt ─────────────────────────────────────

class TestQuizGenerationPrompt:
    def test_includes_question_count(self):
        ctx = _make_ctx()
        prompt = build_quiz_generation_system_prompt(ctx, num_questions=7)
        assert "7" in prompt

    def test_json_schema_in_prompt(self):
        ctx = _make_ctx()
        prompt = build_quiz_generation_system_prompt(ctx, num_questions=5)
        assert "correct_answer" in prompt
        assert "options" in prompt
        assert "explanation" in prompt

    def test_previous_mistakes_included_when_present(self):
        ctx = _make_ctx(previous_mistakes=["forgot base case", "wrong boundary"])
        prompt = build_quiz_generation_system_prompt(ctx, num_questions=3)
        assert "forgot base case" in prompt

    def test_no_mistakes_section_when_empty(self):
        ctx = _make_ctx(previous_mistakes=[])
        prompt = build_quiz_generation_system_prompt(ctx, num_questions=3)
        # Should not contain empty mistakes reference
        assert "The student has previously made mistakes" not in prompt


# ─── build_feedback_system_prompt ────────────────────────────────────────────

class TestFeedbackPrompt:
    def test_returns_string(self):
        ctx = _make_ctx()
        assert isinstance(build_feedback_system_prompt(ctx), str)

    def test_does_not_ask_llm_to_determine_correctness(self):
        ctx = _make_ctx()
        prompt = build_feedback_system_prompt(ctx)
        # LLM is told correctness is provided — it should not independently judge
        assert "already determined" in prompt.lower() or "provided" in prompt.lower()


# ─── build_summary_system_prompt ─────────────────────────────────────────────

class TestSummaryPrompt:
    def test_json_schema_in_prompt(self):
        ctx = _make_ctx()
        prompt = build_summary_system_prompt(ctx)
        assert "key_points" in prompt
        assert "quick_review" in prompt
        assert "important_terms" in prompt

    def test_no_rag_claims(self):
        ctx = _make_ctx()
        prompt = build_summary_system_prompt(ctx)
        # Must not claim to be grounded in RAG documents
        assert "chromadb" not in prompt.lower()
        assert "vector" not in prompt.lower()


# ─── build_study_plan_assistance_system_prompt ───────────────────────────────

class TestStudyPlanAssistancePrompt:
    def test_includes_llm_not_creating_plan_instruction(self):
        ctx = _make_ctx()
        prompt = build_study_plan_assistance_system_prompt(ctx)
        assert "EXPLAIN" in prompt.upper() or "MOTIVATE" in prompt.upper()
        assert "NOT" in prompt and "create" in prompt.lower()

    def test_returns_string(self):
        ctx = _make_ctx()
        assert isinstance(build_study_plan_assistance_system_prompt(ctx), str)
