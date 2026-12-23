"""
Pydantic v2 schemas for Phase 6 — LLM Tutor Service API.

Strict validation throughout:
  - maximum length constraints on all string fields
  - Literal types for bounded string enums
  - custom validators for structured outputs (quiz)
  - no Optional fields without explicit None default
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Shared / Base ────────────────────────────────────────────────────────────

class LLMMetadata(BaseModel):
    """Provider metadata attached to LLM responses."""
    provider: str
    model: str | None = None
    is_fallback: bool = False
    provider_mode: Literal["google", "openai", "local", "mock", "unavailable"] | None = None


# ─── 1. Tutor Chat ────────────────────────────────────────────────────────────

class TutorChatRequest(BaseModel):
    """POST /api/v1/tutor/chat"""

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Student's message to the tutor.",
    )
    topic: str = Field(
        ...,
        min_length=0,
        max_length=300,
        description="Educational topic of the conversation.",
    )
    conversation_id: uuid.UUID | None = Field(
        default=None,
        description="Continue an existing conversation. Omit to start a new one.",
    )
    topic_id: uuid.UUID | None = Field(
        default=None,
        description="Internal topic ID for context enrichment.",
    )

    @field_validator("topic", mode="before")
    @classmethod
    def coerce_empty_topic(cls, v: str) -> str:
        """Accept empty string from frontend — convert to 'General'."""
        if isinstance(v, str) and v.strip() == "":
            return "General"
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Can you explain recursion with a simple example?",
                "topic": "Recursion",
            }
        }
    }


class TutorChatResponse(BaseModel):
    """Response from POST /api/v1/tutor/chat"""

    conversation_id: str
    reply: str
    llm: LLMMetadata

    model_config = {"json_schema_extra": {"example": {"conversation_id": "...", "reply": "Let me ask you this..."}}}


# ─── 2. Explanation ───────────────────────────────────────────────────────────

class ExplainRequest(BaseModel):
    """POST /api/v1/tutor/explain"""

    topic: str = Field(..., min_length=1, max_length=300)
    question: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional specific question about the topic.",
    )
    topic_id: uuid.UUID | None = Field(
        default=None,
        description="Internal topic ID for mastery-aware personalisation.",
    )
    difficulty: Literal["beginner", "intermediate", "advanced"] | None = Field(
        default=None,
        description="Override difficulty level.",
    )
    recommendation_id: uuid.UUID | None = Field(
        default=None,
        description="Optional recommendation ID this explanation is linked to.",
    )
    additional_context: list[str] | None = Field(
        default=None,
        description="Reserved for Phase 7 RAG context injection. Ignored in Phase 6.",
    )

    model_config = {"json_schema_extra": {"example": {"topic": "Dynamic Programming"}}}


class ExplainResponse(BaseModel):
    """Response from POST /api/v1/tutor/explain"""

    conversation_id: str
    explanation: str
    topic: str
    mastery_level: str | None = None
    difficulty_level: str | None = None
    llm: LLMMetadata


# ─── 3. Progressive Hints ─────────────────────────────────────────────────────

class HintRequest(BaseModel):
    """POST /api/v1/tutor/hint"""

    topic: str = Field(..., min_length=1, max_length=300)
    problem_context: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The problem the student is working on.",
    )
    hint_level: int = Field(
        ...,
        ge=1,
        le=4,
        description="Hint progression level: 1=vague, 4=near-solution.",
    )
    topic_id: uuid.UUID | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "topic": "Binary Search",
                "problem_context": "Find the index of target in a sorted array.",
                "hint_level": 1,
            }
        }
    }


class HintResponse(BaseModel):
    """Response from POST /api/v1/tutor/hint"""

    conversation_id: str
    hint: str
    hint_level: int
    llm: LLMMetadata


# ─── 4. Quiz Generation ───────────────────────────────────────────────────────

class QuizGenerationRequest(BaseModel):
    """POST /api/v1/tutor/generate-quiz"""

    topic: str = Field(..., min_length=1, max_length=300)
    topic_id: uuid.UUID | None = None
    num_questions: int = Field(default=5, ge=1, le=10)
    difficulty: Literal["beginner", "intermediate", "advanced"] | None = None
    additional_instructions: str | None = Field(default=None, max_length=500)

    model_config = {
        "json_schema_extra": {
            "example": {"topic": "Sorting Algorithms", "num_questions": 5}
        }
    }


class GeneratedQuestion(BaseModel):
    """A single validated quiz question."""

    question: str = Field(..., min_length=5, max_length=1000)
    options: list[str] = Field(..., min_length=2, max_length=4)
    correct_answer: str = Field(..., min_length=1, max_length=500)
    explanation: str = Field(..., min_length=1, max_length=1000)
    difficulty: str = Field(..., min_length=1, max_length=50)
    topic: str = Field(..., min_length=1, max_length=300)

    @field_validator("options")
    @classmethod
    def validate_options(cls, v: list[str]) -> list[str]:
        if len(v) < 2:
            raise ValueError("A question must have at least 2 options")
        if len(v) > 4:
            raise ValueError("A question must have at most 4 options")
        if any(not opt.strip() for opt in v):
            raise ValueError("Options must not be empty")
        return v

    @model_validator(mode="after")
    def correct_answer_in_options(self) -> "GeneratedQuestion":
        if self.correct_answer not in self.options:
            raise ValueError("correct_answer must exactly match one of the options")
        return self


class GeneratedQuiz(BaseModel):
    """Validated structured quiz returned by the LLM."""

    conversation_id: str | None = None
    title: str = Field(..., min_length=1, max_length=300)
    topic: str = Field(..., min_length=1, max_length=300)
    questions: list[GeneratedQuestion] = Field(..., min_length=0)

    @field_validator("questions", mode="before")
    @classmethod
    def validate_questions(cls, v: list) -> list:
        if not isinstance(v, list):
            raise ValueError("questions must be a list")
        return v


# ─── 5. Answer Feedback ───────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    """POST /api/v1/tutor/feedback"""

    topic: str = Field(..., min_length=1, max_length=300)
    question: str = Field(..., min_length=1, max_length=1000)
    student_answer: str = Field(..., min_length=1, max_length=2000)
    correct_answer: str | None = Field(default=None, max_length=1000)
    is_correct: bool | None = None
    explanation: str | None = Field(default=None, max_length=2000)
    topic_id: uuid.UUID | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "topic": "Sorting Algorithms",
                "question": "What is the time complexity of merge sort?",
                "student_answer": "O(n log n)",
                "correct_answer": "O(n log n)",
                "is_correct": True,
            }
        }
    }


class FeedbackResponse(BaseModel):
    """Response from POST /api/v1/tutor/feedback"""

    conversation_id: str
    feedback: str
    is_correct: bool | None = None
    llm: LLMMetadata


# ─── 6. Summary / Revision Notes ─────────────────────────────────────────────

class SummaryRequest(BaseModel):
    """POST /api/v1/tutor/summarize"""

    topic: str = Field(..., min_length=1, max_length=300)
    topic_id: uuid.UUID | None = None
    additional_context: list[str] | None = Field(
        default=None,
        description="Reserved for Phase 7 RAG context. Ignored in Phase 6.",
    )

    model_config = {"json_schema_extra": {"example": {"topic": "Graph Algorithms"}}}


class RevisionNotes(BaseModel):
    """Structured revision notes returned by the LLM."""

    conversation_id: str | None = None
    title: str = Field(..., min_length=1, max_length=300)
    key_points: list[str] = Field(..., min_length=1)
    important_terms: list[str] = Field(default_factory=list)
    common_mistakes: list[str] = Field(default_factory=list)
    quick_review: str = Field(..., min_length=1, max_length=2000)
    llm: LLMMetadata | None = None


# ─── 7. Study Plan Assistance ────────────────────────────────────────────────

class StudyPlanAssistanceRequest(BaseModel):
    """POST /api/v1/tutor/study-plan-assistance"""

    topic: str = Field(..., min_length=1, max_length=300)
    topic_id: uuid.UUID | None = None
    plan_summary: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Text summary of the active Phase 5 study plan items.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "topic": "Data Structures",
                "plan_summary": "Today: 1. Review Linked Lists (30 min). 2. Practice Binary Trees (20 min).",
            }
        }
    }


class StudyPlanAssistanceResponse(BaseModel):
    """Response from POST /api/v1/tutor/study-plan-assistance"""

    conversation_id: str
    guidance: str
    llm: LLMMetadata


# ─── 8. Conversation Management ──────────────────────────────────────────────

class MessageResponse(BaseModel):
    """A single message in a conversation."""

    id: str
    role: str
    content: str
    provider: str | None = None
    model: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ConversationResponse(BaseModel):
    """Summary of a conversation."""

    id: str
    conversation_type: str
    topic_id: str | None = None
    message_count: int
    created_at: datetime
    ended_at: datetime | None = None
    messages: list[MessageResponse] | None = None

    model_config = {"from_attributes": True}


class ConversationListResponse(BaseModel):
    """Paginated list of conversations."""

    success: bool = True
    data: list[ConversationResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
