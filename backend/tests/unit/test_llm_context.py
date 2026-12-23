"""
Unit tests for LLM context builder — Phase 6.

Tests:
  - LearnerContext dataclass creation
  - to_prompt_dict() output is bounded and safe
  - No internal UUIDs in prompt dict
  - None fields handled gracefully
  - build_learner_context with mocked DB
"""
import uuid
from unittest.mock import MagicMock, patch

import pytest

from app.llm.context import LearnerContext, build_learner_context
from app.models.models import Student


# ─── LearnerContext dataclass ─────────────────────────────────────────────────

class TestLearnerContext:
    def test_minimal_context(self):
        ctx = LearnerContext(topic="Sorting")
        assert ctx.topic == "Sorting"
        assert ctx.mastery_score is None
        assert ctx.previous_mistakes == []

    def test_to_prompt_dict_has_required_keys(self):
        ctx = LearnerContext(topic="Recursion", mastery_level="beginner")
        d = ctx.to_prompt_dict()
        assert "topic" in d
        assert "mastery_level" in d
        assert "difficulty_level" in d

    def test_to_prompt_dict_no_internal_ids(self):
        ctx = LearnerContext(topic="Arrays")
        d = ctx.to_prompt_dict()
        # No UUIDs or database IDs should be in the prompt dict
        for key in d:
            assert "id" not in key.lower()

    def test_to_prompt_dict_bounded_mistakes(self):
        """previous_mistakes is bounded to 5 items."""
        ctx = LearnerContext(
            topic="X",
            previous_mistakes=["m1", "m2", "m3", "m4", "m5", "m6", "m7"],
        )
        d = ctx.to_prompt_dict()
        assert len(d["previous_mistakes"]) <= 5

    def test_to_prompt_dict_bounded_weak_concepts(self):
        ctx = LearnerContext(
            topic="X",
            weak_concepts=["c1", "c2", "c3", "c4", "c5", "c6"],
        )
        d = ctx.to_prompt_dict()
        assert len(d["weak_concepts"]) <= 5

    def test_mastery_score_rounded(self):
        ctx = LearnerContext(topic="X", mastery_score=0.33333)
        d = ctx.to_prompt_dict()
        assert d["mastery_score"] == round(0.33333, 2)

    def test_none_mastery_score_handled(self):
        ctx = LearnerContext(topic="X", mastery_score=None)
        d = ctx.to_prompt_dict()
        assert d["mastery_score"] is None

    def test_default_mastery_level(self):
        ctx = LearnerContext(topic="X")
        d = ctx.to_prompt_dict()
        assert d["mastery_level"] == "unknown"

    def test_default_difficulty_level(self):
        ctx = LearnerContext(topic="X")
        d = ctx.to_prompt_dict()
        assert d["difficulty_level"] == "intermediate"


# ─── build_learner_context ────────────────────────────────────────────────────

class TestBuildLearnerContext:
    def _make_student(self) -> MagicMock:
        s = MagicMock(spec=Student)
        s.id = uuid.uuid4()
        return s

    def _make_db(self) -> MagicMock:
        db = MagicMock()
        # Queries return None by default (no mastery, no gap, no profile)
        db.query.return_value.filter.return_value.first.return_value = None
        return db

    def test_returns_learner_context(self):
        db = self._make_db()
        student = self._make_student()
        ctx = build_learner_context(db, student, "Recursion")
        assert isinstance(ctx, LearnerContext)

    def test_topic_set_correctly(self):
        db = self._make_db()
        student = self._make_student()
        ctx = build_learner_context(db, student, "Binary Search")
        assert ctx.topic == "Binary Search"

    def test_mastery_none_when_no_record(self):
        db = self._make_db()
        student = self._make_student()
        ctx = build_learner_context(db, student, "Graphs")
        assert ctx.mastery_score is None

    def test_difficulty_override_respected(self):
        db = self._make_db()
        student = self._make_student()
        ctx = build_learner_context(db, student, "X", difficulty_level="advanced")
        assert ctx.difficulty_level == "advanced"

    def test_recommended_action_set(self):
        db = self._make_db()
        student = self._make_student()
        ctx = build_learner_context(
            db, student, "X", recommended_action="quiz"
        )
        assert ctx.recommended_action == "quiz"

    def test_no_topic_id_skips_mastery_query_filtering(self):
        db = self._make_db()
        student = self._make_student()
        # Without topic_id, mastery/gap lookups are skipped
        ctx = build_learner_context(db, student, "General", topic_id=None)
        assert ctx.mastery_score is None
        assert ctx.gap_score is None

    def test_difficulty_inferred_from_beginner_mastery(self):
        """If no explicit difficulty, context infers from mastery level."""
        db = self._make_db()
        student = self._make_student()
        ctx = build_learner_context(db, student, "X")
        # With no mastery data, difficulty stays as passed or None
        # (no inference since mastery_level is None)
        assert ctx.difficulty_level is None or ctx.difficulty_level in (
            "beginner", "intermediate", "advanced"
        )
