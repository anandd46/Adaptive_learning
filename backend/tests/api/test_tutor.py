"""
API tests for Phase 6 — LLM Tutor endpoints.

Tests:
  - Authentication: all endpoints require student JWT
  - chat: creates conversation, returns reply
  - explain: returns explanation with metadata
  - hint: valid levels, invalid level rejected
  - generate-quiz: structured output validated
  - feedback: returns feedback text
  - summarize: returns revision notes
  - study-plan-assistance: returns guidance
  - conversations: list, get, delete (ownership)
  - Provider is mocked (no real API calls)

All LLM calls use MockProvider injected via dependency_overrides.
"""
import json
import uuid

import pytest

from app.api.v1.tutor import get_llm_service
from app.core.database import get_db
from app.llm.providers.mock import MockProvider
from app.llm.service import LLMService


# ─── Mock LLM service factory ────────────────────────────────────────────────

def _make_service_override(response_text: str = "Mocked tutor response."):
    """Return a function that provides a mock LLMService as a FastAPI dependency."""
    provider = MockProvider(response_text=response_text)
    service = LLMService(provider=provider)

    def _get_mock_service():
        return service

    return _get_mock_service


def _make_quiz_service_override():
    """Return a service that produces valid quiz JSON."""
    quiz_json = json.dumps({
        "title": "Test Quiz",
        "topic": "Recursion",
        "questions": [
            {
                "question": "What stops recursion?",
                "options": ["Base case", "Loop", "Break", "Return"],
                "correct_answer": "Base case",
                "explanation": "The base case stops the recursion.",
                "difficulty": "beginner",
                "topic": "Recursion",
            }
        ],
    })
    provider = MockProvider(response_text=quiz_json)
    service = LLMService(provider=provider)

    def _get():
        return service

    return _get


def _make_summary_service_override():
    """Return a service that produces valid revision notes JSON."""
    notes_json = json.dumps({
        "title": "Recursion Notes",
        "key_points": ["Base case terminates", "Stack grows with each call"],
        "important_terms": ["base case: stopping condition", "recursive call: self-reference"],
        "common_mistakes": ["Missing base case", "Wrong return value"],
        "quick_review": "Recursion is a function that calls itself with a smaller input.",
    })
    provider = MockProvider(response_text=notes_json)
    service = LLMService(provider=provider)

    def _get():
        return service

    return _get


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _register_student(client, email="tutor_test@example.com"):
    client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "testpassword123",
        "full_name": "Tutor Test Student",
        "role": "student",
    })
    resp = client.post("/api/v1/auth/login", json={
        "email": email,
        "password": "testpassword123",
    })
    data = resp.json()["data"]
    return {"Authorization": f"Bearer {data['access_token']}"}


def _register_second_student(client):
    email = "tutor_test2@example.com"
    client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "testpassword456",
        "full_name": "Second Student",
        "role": "student",
    })
    resp = client.post("/api/v1/auth/login", json={
        "email": email,
        "password": "testpassword456",
    })
    data = resp.json()["data"]
    return {"Authorization": f"Bearer {data['access_token']}"}


# ─── Authentication Tests ─────────────────────────────────────────────────────

class TestTutorAuth:
    def test_chat_unauthenticated(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        resp = client.post("/api/v1/tutor/chat", json={"message": "Hi", "topic": "Recursion"})
        assert resp.status_code == 401
        client.app.dependency_overrides.clear()

    def test_explain_unauthenticated(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        resp = client.post("/api/v1/tutor/explain", json={"topic": "Sorting"})
        assert resp.status_code == 401
        client.app.dependency_overrides.clear()

    def test_conversations_unauthenticated(self, client):
        resp = client.get("/api/v1/tutor/conversations")
        assert resp.status_code == 401

    def test_hint_unauthenticated(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        resp = client.post("/api/v1/tutor/hint", json={
            "topic": "Sorting", "problem_context": "Sort array", "hint_level": 1
        })
        assert resp.status_code == 401
        client.app.dependency_overrides.clear()


# ─── Chat Tests ───────────────────────────────────────────────────────────────

class TestTutorChat:
    def test_chat_creates_conversation(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "chat_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "Explain recursion", "topic": "Recursion"},
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "conversation_id" in data
        assert "reply" in data
        assert data["reply"] == "Mocked tutor response."
        assert data["llm"]["provider"] == "mock"
        client.app.dependency_overrides.clear()

    def test_chat_empty_message_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "chat_test2@example.com")

        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "", "topic": "Recursion"},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()

    def test_chat_message_too_long_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "chat_test3@example.com")

        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "x" * 4001, "topic": "Recursion"},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()

    def test_chat_missing_topic_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "chat_test4@example.com")

        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "Hello"},  # missing topic
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()


# ─── Explain Tests ────────────────────────────────────────────────────────────

class TestTutorExplain:
    def test_explain_returns_explanation(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "explain_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/explain",
            json={"topic": "Binary Search"},
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["explanation"] == "Mocked tutor response."
        assert data["topic"] == "Binary Search"
        assert "conversation_id" in data
        client.app.dependency_overrides.clear()

    def test_explain_empty_topic_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "explain_test2@example.com")

        resp = client.post(
            "/api/v1/tutor/explain",
            json={"topic": ""},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()


# ─── Hint Tests ───────────────────────────────────────────────────────────────

class TestTutorHint:
    def test_hint_level_1_returns_hint(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "hint_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/hint",
            json={"topic": "Sorting", "problem_context": "Sort an array", "hint_level": 1},
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["hint"]
        assert data["hint_level"] == 1
        client.app.dependency_overrides.clear()

    def test_invalid_hint_level_zero_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "hint_test2@example.com")

        resp = client.post(
            "/api/v1/tutor/hint",
            json={"topic": "Sorting", "problem_context": "Sort an array", "hint_level": 0},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()

    def test_invalid_hint_level_5_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "hint_test3@example.com")

        resp = client.post(
            "/api/v1/tutor/hint",
            json={"topic": "Sorting", "problem_context": "Sort an array", "hint_level": 5},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()


# ─── Quiz Generation Tests ────────────────────────────────────────────────────

class TestTutorQuiz:
    def test_quiz_generates_valid_structure(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_quiz_service_override()
        headers = _register_student(client, "quiz_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/generate-quiz",
            json={"topic": "Recursion", "num_questions": 1},
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["title"]
        assert data["topic"]
        assert isinstance(data["questions"], list)
        client.app.dependency_overrides.clear()

    def test_quiz_zero_questions_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_quiz_service_override()
        headers = _register_student(client, "quiz_test2@example.com")

        resp = client.post(
            "/api/v1/tutor/generate-quiz",
            json={"topic": "Recursion", "num_questions": 0},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()

    def test_quiz_too_many_questions_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_quiz_service_override()
        headers = _register_student(client, "quiz_test3@example.com")

        resp = client.post(
            "/api/v1/tutor/generate-quiz",
            json={"topic": "Recursion", "num_questions": 11},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()


# ─── Feedback Tests ───────────────────────────────────────────────────────────

class TestTutorFeedback:
    def test_feedback_returns_text(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "feedback_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/feedback",
            json={
                "topic": "Sorting",
                "question": "What is bubble sort?",
                "student_answer": "A comparison sort",
                "is_correct": True,
            },
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["feedback"]
        assert data["is_correct"] is True
        client.app.dependency_overrides.clear()

    def test_feedback_empty_question_rejected(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "feedback_test2@example.com")

        resp = client.post(
            "/api/v1/tutor/feedback",
            json={"topic": "T", "question": "", "student_answer": "A"},
            headers=headers,
        )
        assert resp.status_code == 422
        client.app.dependency_overrides.clear()


# ─── Summarize Tests ──────────────────────────────────────────────────────────

class TestTutorSummarize:
    def test_summarize_returns_revision_notes(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_summary_service_override()
        headers = _register_student(client, "summary_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/summarize",
            json={"topic": "Recursion"},
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["title"]
        assert isinstance(data["key_points"], list)
        assert len(data["key_points"]) > 0
        assert data["quick_review"]
        client.app.dependency_overrides.clear()


# ─── Study Plan Assistance Tests ─────────────────────────────────────────────

class TestStudyPlanAssistance:
    def test_study_plan_returns_guidance(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "spa_test1@example.com")

        resp = client.post(
            "/api/v1/tutor/study-plan-assistance",
            json={
                "topic": "Data Structures",
                "plan_summary": "Day 1: Review Linked Lists (30 min)",
            },
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["guidance"]
        assert "conversation_id" in data
        client.app.dependency_overrides.clear()


# ─── Conversation Management Tests ───────────────────────────────────────────

class TestConversationManagement:
    def test_list_conversations_returns_empty_initially(self, client):
        headers = _register_student(client, "conv_list1@example.com")
        resp = client.get("/api/v1/tutor/conversations", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert isinstance(data["data"], list)
        assert data["total"] >= 0

    def test_get_nonexistent_conversation_404(self, client):
        headers = _register_student(client, "conv_get1@example.com")
        fake_id = uuid.uuid4()
        resp = client.get(f"/api/v1/tutor/conversations/{fake_id}", headers=headers)
        assert resp.status_code == 404

    def test_delete_nonexistent_conversation_404(self, client):
        headers = _register_student(client, "conv_del1@example.com")
        fake_id = uuid.uuid4()
        resp = client.delete(f"/api/v1/tutor/conversations/{fake_id}", headers=headers)
        assert resp.status_code == 404

    def test_student_cannot_access_others_conversation(self, client):
        """Student A cannot read Student B's conversation."""
        client.app.dependency_overrides[get_llm_service] = _make_service_override()

        headers_a = _register_student(client, "conv_owner_a@example.com")
        headers_b = _register_second_student(client)

        # Create a conversation as student A
        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "Hi", "topic": "Arrays"},
            headers=headers_a,
        )
        assert resp.status_code == 200
        conv_id = resp.json()["conversation_id"]

        # Student B tries to access it
        resp2 = client.get(
            f"/api/v1/tutor/conversations/{conv_id}",
            headers=headers_b,
        )
        assert resp2.status_code in (403, 404)

        client.app.dependency_overrides.clear()

    def test_student_cannot_delete_others_conversation(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()

        headers_a = _register_student(client, "conv_del_a@example.com")
        headers_b = _register_second_student(client)

        # Create conversation as student A
        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "Hello", "topic": "Graphs"},
            headers=headers_a,
        )
        assert resp.status_code == 200
        conv_id = resp.json()["conversation_id"]

        # Student B tries to delete it
        resp2 = client.delete(
            f"/api/v1/tutor/conversations/{conv_id}",
            headers=headers_b,
        )
        assert resp2.status_code in (403, 404)

        client.app.dependency_overrides.clear()

    def test_conversation_appears_in_list_after_chat(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "conv_list2@example.com")

        # Get initial count
        resp0 = client.get("/api/v1/tutor/conversations", headers=headers)
        initial_total = resp0.json()["total"]

        # Create conversation
        client.post(
            "/api/v1/tutor/chat",
            json={"message": "Hello", "topic": "Trees"},
            headers=headers,
        )

        # Count should increase by 1
        resp1 = client.get("/api/v1/tutor/conversations", headers=headers)
        assert resp1.json()["total"] == initial_total + 1

        client.app.dependency_overrides.clear()

    def test_delete_conversation_removes_it(self, client):
        client.app.dependency_overrides[get_llm_service] = _make_service_override()
        headers = _register_student(client, "conv_del2@example.com")

        # Create conversation
        resp = client.post(
            "/api/v1/tutor/chat",
            json={"message": "Hello", "topic": "Heaps"},
            headers=headers,
        )
        conv_id = resp.json()["conversation_id"]

        # Delete it
        resp_del = client.delete(f"/api/v1/tutor/conversations/{conv_id}", headers=headers)
        assert resp_del.status_code == 204

        # Should now be 404
        resp_get = client.get(f"/api/v1/tutor/conversations/{conv_id}", headers=headers)
        assert resp_get.status_code == 404

        client.app.dependency_overrides.clear()
