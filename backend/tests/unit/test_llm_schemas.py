"""
Unit tests for LLM schemas — Phase 6.

Tests Pydantic validation rules:
  - GeneratedQuestion: correct_answer in options
  - GeneratedQuestion: options count bounds
  - GeneratedQuiz: questions list
  - RevisionNotes: required fields
  - TutorChatRequest: message length
  - HintRequest: hint_level bounds
"""
import pytest
from pydantic import ValidationError

from app.schemas.llm import (
    FeedbackRequest,
    GeneratedQuestion,
    GeneratedQuiz,
    HintRequest,
    RevisionNotes,
    TutorChatRequest,
)


# ─── GeneratedQuestion ────────────────────────────────────────────────────────

class TestGeneratedQuestion:
    def _valid(self, **kwargs) -> dict:
        base = {
            "question": "What is the time complexity of binary search?",
            "options": ["O(n)", "O(log n)", "O(n log n)", "O(1)"],
            "correct_answer": "O(log n)",
            "explanation": "Binary search halves the search space each step.",
            "difficulty": "intermediate",
            "topic": "Algorithms",
        }
        base.update(kwargs)
        return base

    def test_valid_question(self):
        q = GeneratedQuestion.model_validate(self._valid())
        assert q.correct_answer == "O(log n)"

    def test_correct_answer_not_in_options_raises(self):
        with pytest.raises(ValidationError, match="correct_answer must exactly match"):
            GeneratedQuestion.model_validate(
                self._valid(correct_answer="O(n²)")
            )

    def test_too_few_options_raises(self):
        with pytest.raises(ValidationError):
            GeneratedQuestion.model_validate(self._valid(options=["Only one"]))

    def test_too_many_options_raises(self):
        with pytest.raises(ValidationError):
            GeneratedQuestion.model_validate(
                self._valid(options=["A", "B", "C", "D", "E"])
            )

    def test_empty_option_raises(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            GeneratedQuestion.model_validate(
                self._valid(options=["O(n)", "", "O(n log n)", "O(1)"])
            )

    def test_empty_question_raises(self):
        with pytest.raises(ValidationError):
            GeneratedQuestion.model_validate(self._valid(question=""))

    def test_empty_explanation_raises(self):
        with pytest.raises(ValidationError):
            GeneratedQuestion.model_validate(self._valid(explanation=""))

    def test_minimum_two_options_allowed(self):
        data = self._valid(options=["O(n)", "O(log n)"], correct_answer="O(n)")
        q = GeneratedQuestion.model_validate(data)
        assert len(q.options) == 2


# ─── GeneratedQuiz ────────────────────────────────────────────────────────────

class TestGeneratedQuiz:
    def test_valid_quiz(self):
        quiz = GeneratedQuiz.model_validate({
            "title": "Algorithms Quiz",
            "topic": "Algorithms",
            "questions": [
                {
                    "question": "What is binary search?",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer": "B",
                    "explanation": "B is correct.",
                    "difficulty": "beginner",
                    "topic": "Algorithms",
                }
            ],
        })
        assert quiz.title == "Algorithms Quiz"
        assert len(quiz.questions) == 1

    def test_empty_questions_list_allowed(self):
        quiz = GeneratedQuiz.model_validate({
            "title": "Empty Quiz",
            "topic": "Algorithms",
            "questions": [],
        })
        assert quiz.questions == []

    def test_missing_title_raises(self):
        with pytest.raises(ValidationError):
            GeneratedQuiz.model_validate({"topic": "Algorithms", "questions": []})

    def test_questions_not_list_raises(self):
        with pytest.raises(ValidationError):
            GeneratedQuiz.model_validate({
                "title": "Q",
                "topic": "T",
                "questions": "not a list",
            })


# ─── TutorChatRequest ─────────────────────────────────────────────────────────

class TestTutorChatRequest:
    def test_valid_request(self):
        req = TutorChatRequest(message="Hello", topic="Recursion")
        assert req.message == "Hello"

    def test_empty_message_raises(self):
        with pytest.raises(ValidationError):
            TutorChatRequest(message="", topic="Recursion")

    def test_message_too_long_raises(self):
        with pytest.raises(ValidationError):
            TutorChatRequest(message="x" * 4001, topic="Recursion")

    def test_topic_too_long_raises(self):
        with pytest.raises(ValidationError):
            TutorChatRequest(message="Hi", topic="t" * 301)

    def test_no_conversation_id_by_default(self):
        req = TutorChatRequest(message="Hi", topic="Arrays")
        assert req.conversation_id is None


# ─── HintRequest ─────────────────────────────────────────────────────────────

class TestHintRequest:
    def test_valid_hint_levels(self):
        for level in range(1, 5):
            req = HintRequest(
                topic="Sorting",
                problem_context="Sort an array.",
                hint_level=level,
            )
            assert req.hint_level == level

    def test_level_zero_raises(self):
        with pytest.raises(ValidationError):
            HintRequest(topic="T", problem_context="P", hint_level=0)

    def test_level_five_raises(self):
        with pytest.raises(ValidationError):
            HintRequest(topic="T", problem_context="P", hint_level=5)


# ─── RevisionNotes ────────────────────────────────────────────────────────────

class TestRevisionNotes:
    def test_valid_notes(self):
        notes = RevisionNotes.model_validate({
            "title": "Binary Search Notes",
            "key_points": ["Requires sorted array", "O(log n) complexity"],
            "important_terms": ["mid: middle index"],
            "common_mistakes": ["Not updating boundaries"],
            "quick_review": "Binary search divides and conquers.",
        })
        assert len(notes.key_points) == 2

    def test_missing_quick_review_raises(self):
        with pytest.raises(ValidationError):
            RevisionNotes.model_validate({
                "title": "T",
                "key_points": ["p"],
                "important_terms": [],
                "common_mistakes": [],
            })


# ─── FeedbackRequest ──────────────────────────────────────────────────────────

class TestFeedbackRequest:
    def test_valid_feedback(self):
        req = FeedbackRequest(
            topic="Sorting",
            question="What is bubble sort?",
            student_answer="A comparison-based sort",
            is_correct=True,
        )
        assert req.is_correct is True

    def test_empty_question_raises(self):
        with pytest.raises(ValidationError):
            FeedbackRequest(
                topic="T",
                question="",
                student_answer="A",
            )
