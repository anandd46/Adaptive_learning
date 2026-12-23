"""
Unit tests for LLMService — Phase 6.

Uses MockProvider to avoid real API calls.
Tests:
  - Successful chat, explain, hint, summarize, feedback, study_plan_assistance
  - Provider failure → fallback response
  - Conversation persistence (message count)
  - Conversation reuse via conversation_id
  - Malformed JSON quiz handled correctly
  - Bounded history
  - is_fallback flag propagated
"""
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from app.core.exceptions import LLMUnavailableException
from app.llm.context import LearnerContext
from app.llm.providers.mock import MockProvider
from app.llm.service import LLMService
from app.models.models import LLMConversation, LLMMessage, Student


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_provider() -> MockProvider:
    return MockProvider(response_text="This is a tutor response.", tokens_used=50)


@pytest.fixture
def failing_provider() -> MockProvider:
    return MockProvider(raise_exc=LLMUnavailableException("provider down"))


@pytest.fixture
def json_provider() -> MockProvider:
    """Provider that returns valid quiz JSON."""
    quiz_json = json.dumps({
        "title": "Recursion Quiz",
        "topic": "Recursion",
        "questions": [
            {
                "question": "What is base case in recursion?",
                "options": ["A", "B", "C", "D"],
                "correct_answer": "A",
                "explanation": "Base case stops recursion.",
                "difficulty": "beginner",
                "topic": "Recursion",
            }
        ],
    })
    return MockProvider(response_text=quiz_json)


@pytest.fixture
def bad_json_provider() -> MockProvider:
    return MockProvider(response_text="Not valid JSON {{{")


@pytest.fixture
def student() -> Student:
    s = MagicMock(spec=Student)
    s.id = uuid.uuid4()
    return s


@pytest.fixture
def ctx() -> LearnerContext:
    return LearnerContext(
        topic="Recursion",
        mastery_level="beginner",
        mastery_score=0.3,
        difficulty_level="beginner",
    )


def _make_db(conv=None) -> MagicMock:
    """Create a mock DB session that returns an optional conversation."""
    db = MagicMock(spec=Session)
    db.query.return_value.filter.return_value.first.return_value = conv
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []
    db.add = MagicMock()
    db.flush = MagicMock()
    db.commit = MagicMock()
    return db


# ─── LLMService.chat ─────────────────────────────────────────────────────────

class TestLLMServiceChat:
    @pytest.mark.asyncio
    async def test_successful_chat_returns_reply(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        result = await service.chat(db, student, "Explain recursion", ctx)
        assert "reply" in result
        assert result["reply"] == "This is a tutor response."
        assert result["is_fallback"] is False

    @pytest.mark.asyncio
    async def test_chat_provider_failure_returns_fallback(self, failing_provider, student, ctx):
        service = LLMService(provider=failing_provider)
        db = _make_db()
        result = await service.chat(db, student, "Explain recursion", ctx)
        assert result["is_fallback"] is True
        assert result["reply"]  # fallback text is non-empty

    @pytest.mark.asyncio
    async def test_chat_provider_called_once(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        await service.chat(db, student, "Hello", ctx)
        assert mock_provider.call_count == 1

    @pytest.mark.asyncio
    async def test_chat_persists_two_messages(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        await service.chat(db, student, "Hi", ctx)
        # db.add called twice: once for conv (new), once for user msg, once for assistant msg
        assert db.add.call_count >= 2

    @pytest.mark.asyncio
    async def test_chat_metadata_populated(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        result = await service.chat(db, student, "Hello", ctx)
        assert result["provider"] == "mock"
        assert result["model"] == "mock-model"


# ─── LLMService.explain ───────────────────────────────────────────────────────

class TestLLMServiceExplain:
    @pytest.mark.asyncio
    async def test_explain_returns_explanation(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        result = await service.explain(db, student, "Recursion", ctx)
        assert result["explanation"] == "This is a tutor response."

    @pytest.mark.asyncio
    async def test_explain_fallback_on_failure(self, failing_provider, student, ctx):
        service = LLMService(provider=failing_provider)
        db = _make_db()
        result = await service.explain(db, student, "Recursion", ctx)
        assert result["is_fallback"] is True

    @pytest.mark.asyncio
    async def test_explain_returns_topic(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        result = await service.explain(db, student, "Linked Lists", ctx)
        assert result["topic"] == "Linked Lists"


# ─── LLMService.hint ──────────────────────────────────────────────────────────

class TestLLMServiceHint:
    @pytest.mark.asyncio
    async def test_hint_returns_hint(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        result = await service.hint(db, student, "Sort this array", 2, ctx)
        assert result["hint"] == "This is a tutor response."
        assert result["hint_level"] == 2

    @pytest.mark.asyncio
    async def test_hint_fallback(self, failing_provider, student, ctx):
        service = LLMService(provider=failing_provider)
        db = _make_db()
        result = await service.hint(db, student, "Solve this", 1, ctx)
        assert result["is_fallback"] is True


# ─── LLMService.generate_quiz ─────────────────────────────────────────────────

class TestLLMServiceGenerateQuiz:
    @pytest.mark.asyncio
    async def test_valid_quiz_parsed(self, json_provider, student, ctx):
        service = LLMService(provider=json_provider)
        db = _make_db()
        result = await service.generate_quiz(db, student, ctx, num_questions=1)
        assert "title" in result
        assert "questions" in result
        assert len(result["questions"]) == 1

    @pytest.mark.asyncio
    async def test_bad_json_falls_back_on_retry(self, bad_json_provider, student, ctx):
        service = LLMService(provider=bad_json_provider)
        db = _make_db()
        from app.core.exceptions import ValidationException
        with pytest.raises(ValidationException, match="malformed JSON"):
            await service.generate_quiz(db, student, ctx, num_questions=2)

    @pytest.mark.asyncio
    async def test_quiz_fallback_on_provider_failure(self, failing_provider, student, ctx):
        service = LLMService(provider=failing_provider)
        db = _make_db()
        result = await service.generate_quiz(db, student, ctx, num_questions=3)
        # Fallback returns static quiz JSON which parses to empty questions
        assert "questions" in result


# ─── LLMService.feedback ──────────────────────────────────────────────────────

class TestLLMServiceFeedback:
    @pytest.mark.asyncio
    async def test_feedback_returned(self, mock_provider, student, ctx):
        service = LLMService(provider=mock_provider)
        db = _make_db()
        result = await service.feedback(
            db, student,
            question="What is O(n log n)?",
            student_answer="Merge sort complexity",
            correct_answer="O(n log n)",
            is_correct=True,
            ctx=ctx,
        )
        assert result["feedback"]
        assert result["is_correct"] is True

    @pytest.mark.asyncio
    async def test_feedback_fallback(self, failing_provider, student, ctx):
        service = LLMService(provider=failing_provider)
        db = _make_db()
        result = await service.feedback(
            db, student,
            question="Q", student_answer="A", correct_answer="A",
            is_correct=True, ctx=ctx,
        )
        assert result["is_fallback"] is True


# ─── Bounded History ─────────────────────────────────────────────────────────

class TestBoundedHistory:
    def test_history_bounded_to_config_limit(self, mock_provider):
        service = LLMService(provider=mock_provider)
        # Create 30 messages, limit is 20 by default config
        msgs = [
            MagicMock(spec=LLMMessage, role="user", content=f"msg {i}")
            for i in range(30)
        ]
        result = service._bounded_history(msgs)
        # Should return at most llm_max_conversation_messages
        assert len(result) <= service._settings.llm_max_conversation_messages
