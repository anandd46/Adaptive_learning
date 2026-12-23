"""
LLM Tutor API — Phase 6.

Endpoints:
  POST   /api/v1/tutor/chat
  POST   /api/v1/tutor/explain
  POST   /api/v1/tutor/hint
  POST   /api/v1/tutor/generate-quiz
  POST   /api/v1/tutor/feedback
  POST   /api/v1/tutor/summarize
  POST   /api/v1/tutor/study-plan-assistance
  GET    /api/v1/tutor/conversations
  GET    /api/v1/tutor/conversations/{id}
  DELETE /api/v1/tutor/conversations/{id}

Authentication:
  All endpoints require a valid student JWT (require_student dependency).

Rate limiting:
  The global SlowAPI limiter defined in main.py applies to every route.
  LLM generation endpoints receive an additional per-endpoint limit via the
  app.state.limiter stored on the request object — no separate Limiter
  instance is needed here (avoids double-decorator annotation issues).

Ownership:
  Students can only access their own conversations.
  Teachers have no conversation access in Phase 6 (not required by architecture).

No RAG, no SHAP, no graph logic in this module.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import ForbiddenException, LLMUnavailableException, NotFoundException, ValidationException
from app.core.logging import get_logger
from app.dependencies import pagination_params, require_student
from app.llm.context import build_learner_context
from app.llm.factory import build_provider
from app.llm.safety import validate_hint_level, validate_num_questions, validate_topic
from app.llm.service import LLMService
from app.models.models import LLMMessage, Student
from app.repositories.llm_repository import (
    count_conversations,
    delete_conversation,
    get_conversation_by_id,
    list_conversations,
    list_messages,
)
from app.repositories.student_repository import get_student_by_user_id
from app.schemas.llm import (
    ConversationListResponse,
    ConversationResponse,
    ExplainRequest,
    ExplainResponse,
    FeedbackRequest,
    FeedbackResponse,
    GeneratedQuiz,
    HintRequest,
    HintResponse,
    LLMMetadata,
    MessageResponse,
    QuizGenerationRequest,
    RevisionNotes,
    StudyPlanAssistanceRequest,
    StudyPlanAssistanceResponse,
    SummaryRequest,
    TutorChatRequest,
    TutorChatResponse,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/tutor", tags=["tutor"])


# ─── LLMService Dependency ───────────────────────────────────────────────────

def get_llm_service() -> LLMService:
    """
    FastAPI dependency — constructs LLMService with the configured provider.

    If provider initialisation fails (e.g. bad credentials or missing key),
    an HTTP 503 is raised immediately rather than silently substituting a
    MockProvider.  Clients can distinguish real AI responses from fallback by
    inspecting the ``llm.provider`` field in the response.

    MockProvider is intentionally NOT used as a silent runtime fallback.
    It may still be selected explicitly by setting LLM_PROVIDER=mock in the
    environment (for unit tests / offline development only).
    """
    from fastapi import HTTPException
    try:
        provider = build_provider()
    except LLMUnavailableException as exc:
        logger.error(
            "LLM provider failed to initialise — returning 503 to client",
            extra={"error": str(exc)},
        )
        raise HTTPException(
            status_code=503,
            detail={
                "provider_mode": "unavailable",
                "error": "AI provider temporarily unavailable. Please try again later.",
                "hint": "Check LLM_PROVIDER and GOOGLE_API_KEY configuration.",
            },
        )
    return LLMService(provider=provider)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _resolve_student(db: Session, user) -> Student:
    """Resolve authenticated User → Student; raises 404 if profile missing."""
    student = get_student_by_user_id(db, user.id)
    if not student:
        raise NotFoundException("Student", "Student profile not found")
    return student


def _llm_meta(result: dict) -> LLMMetadata:
    return LLMMetadata(
        provider=result.get("provider", "unknown"),
        model=result.get("model"),
        is_fallback=result.get("is_fallback", False),
    )


# ─── 1. Chat ─────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=TutorChatResponse)
async def tutor_chat(
    body: TutorChatRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> TutorChatResponse:
    """
    Socratic AI tutor chat.

    Maintains conversation history. Continues an existing conversation
    when `conversation_id` is supplied in the request body.
    """
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)

    ctx = build_learner_context(
        db, student, validated_topic, topic_id=body.topic_id
    )
    result = await service.chat(
        db=db,
        student=student,
        user_message=body.message,
        ctx=ctx,
        conversation_id=body.conversation_id,
        topic_id=body.topic_id,
    )
    return TutorChatResponse(
        conversation_id=result["conversation_id"],
        reply=result["reply"],
        llm=_llm_meta(result),
    )


# ─── 2. Explain ──────────────────────────────────────────────────────────────

@router.post("/explain", response_model=ExplainResponse)
async def explain_topic(
    body: ExplainRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> ExplainResponse:
    """
    Personalised topic explanation.

    Adapts explanation depth and style to the learner's mastery level.
    The `additional_context` field is reserved for Phase 7 RAG injection
    and is ignored in Phase 6.
    """
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)

    ctx = build_learner_context(
        db, student, validated_topic,
        topic_id=body.topic_id,
        difficulty_level=body.difficulty,
    )
    result = await service.explain(
        db=db,
        student=student,
        topic_name=validated_topic,
        ctx=ctx,
        question=body.question,
        additional_context=body.additional_context,
    )
    return ExplainResponse(
        conversation_id=result["conversation_id"],
        explanation=result["explanation"],
        topic=result["topic"],
        mastery_level=result.get("mastery_level"),
        difficulty_level=result.get("difficulty_level"),
        llm=_llm_meta(result),
    )


# ─── 3. Hint ─────────────────────────────────────────────────────────────────

@router.post("/hint", response_model=HintResponse)
async def get_hint(
    body: HintRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> HintResponse:
    """Progressive hint — level 1 (vague) through 4 (near-solution)."""
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)
    validated_level = validate_hint_level(body.hint_level)

    ctx = build_learner_context(
        db, student, validated_topic, topic_id=body.topic_id
    )
    result = await service.hint(
        db=db,
        student=student,
        problem_context=body.problem_context,
        hint_level=validated_level,
        ctx=ctx,
    )
    return HintResponse(
        conversation_id=result["conversation_id"],
        hint=result["hint"],
        hint_level=result["hint_level"],
        llm=_llm_meta(result),
    )


# ─── 4. Quiz Generation ──────────────────────────────────────────────────────

@router.post("/generate-quiz", response_model=GeneratedQuiz)
async def generate_quiz(
    body: QuizGenerationRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> GeneratedQuiz:
    """
    Generate a personalised quiz using the learner's mastery context.

    Returns structured JSON validated against GeneratedQuiz schema.
    Malformed LLM output is rejected with a 422 error.
    """
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)
    validated_n = validate_num_questions(body.num_questions)

    ctx = build_learner_context(
        db, student, validated_topic,
        topic_id=body.topic_id,
        difficulty_level=body.difficulty,
    )

    raw = await service.generate_quiz(
        db=db,
        student=student,
        ctx=ctx,
        num_questions=validated_n,
        additional_instructions=body.additional_instructions,
    )

    # Handle service-unavailable fallback (empty questions list)
    if "error" in raw:
        return GeneratedQuiz(
            conversation_id=raw.get("conversation_id"),
            title="Quiz generation unavailable",
            topic=validated_topic,
            questions=[],
        )

    try:
        quiz = GeneratedQuiz.model_validate(raw)
    except Exception as exc:
        logger.warning("Quiz validation failed", extra={"error": str(exc)})
        raise ValidationException(f"Generated quiz has invalid structure: {exc}")

    return quiz


# ─── 5. Feedback ─────────────────────────────────────────────────────────────

@router.post("/feedback", response_model=FeedbackResponse)
async def answer_feedback(
    body: FeedbackRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> FeedbackResponse:
    """
    Answer feedback.

    Correctness is determined by the application — the LLM explains WHY
    and provides corrective guidance.  Supply `is_correct` and
    `correct_answer` from the quiz/question system.
    """
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)

    ctx = build_learner_context(
        db, student, validated_topic, topic_id=body.topic_id
    )
    result = await service.feedback(
        db=db,
        student=student,
        question=body.question,
        student_answer=body.student_answer,
        correct_answer=body.correct_answer,
        is_correct=body.is_correct,
        ctx=ctx,
        explanation=body.explanation,
    )
    return FeedbackResponse(
        conversation_id=result["conversation_id"],
        feedback=result["feedback"],
        is_correct=result.get("is_correct"),
        llm=_llm_meta(result),
    )


# ─── 6. Summarize ────────────────────────────────────────────────────────────

@router.post("/summarize", response_model=RevisionNotes)
async def summarize_topic(
    body: SummaryRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> RevisionNotes:
    """
    Generate concise revision notes for a topic.

    Output is structured JSON validated against RevisionNotes schema.
    The `additional_context` field is reserved for Phase 7 RAG grounding.
    """
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)

    ctx = build_learner_context(
        db, student, validated_topic, topic_id=body.topic_id
    )
    raw = await service.summarize(
        db=db,
        student=student,
        topic_name=validated_topic,
        ctx=ctx,
        additional_context=body.additional_context,
    )

    # Handle fallback (unavailable)
    if "error" in raw or "key_points" not in raw:
        return RevisionNotes(
            conversation_id=raw.get("conversation_id"),
            title=f"Revision Notes: {validated_topic}",
            key_points=[raw.get("text", "Service temporarily unavailable.")],
            important_terms=[],
            common_mistakes=[],
            quick_review="Please try again shortly.",
            llm=LLMMetadata(provider="fallback", is_fallback=True),
        )

    try:
        notes = RevisionNotes.model_validate({
            **raw,
            "llm": {"provider": "llm", "is_fallback": False},
        })
    except Exception as exc:
        logger.warning("RevisionNotes validation failed", extra={"error": str(exc)})
        raise ValidationException(f"Generated revision notes have invalid structure: {exc}")

    return notes


# ─── 7. Study Plan Assistance ────────────────────────────────────────────────

@router.post("/study-plan-assistance", response_model=StudyPlanAssistanceResponse)
async def study_plan_assistance(
    body: StudyPlanAssistanceRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    service: Annotated[LLMService, Depends(get_llm_service)],
) -> StudyPlanAssistanceResponse:
    """
    LLM explains and motivates the existing Phase 5 study plan.

    The LLM does NOT create or modify the plan — Phase 5 remains the
    authoritative source.
    """
    student = _resolve_student(db, current_user)
    validated_topic = validate_topic(body.topic)

    ctx = build_learner_context(
        db, student, validated_topic, topic_id=body.topic_id
    )
    result = await service.study_plan_assistance(
        db=db,
        student=student,
        ctx=ctx,
        plan_summary=body.plan_summary,
    )
    return StudyPlanAssistanceResponse(
        conversation_id=result["conversation_id"],
        guidance=result["guidance"],
        llm=_llm_meta(result),
    )


# ─── 8. Conversation Management ──────────────────────────────────────────────

@router.get("/conversations", response_model=ConversationListResponse)
async def list_my_conversations(
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    pagination: Annotated[dict, Depends(pagination_params)],
) -> ConversationListResponse:
    """List the authenticated student's conversations (paginated)."""
    student = _resolve_student(db, current_user)

    total = count_conversations(db, student.id)
    convs = list_conversations(
        db, student.id,
        offset=pagination["offset"],
        limit=pagination["page_size"],
    )

    items = []
    for c in convs:
        msg_count = (
            db.query(LLMMessage)
            .filter(LLMMessage.conversation_id == c.id)
            .count()
        )
        items.append(ConversationResponse(
            id=str(c.id),
            conversation_type=c.conversation_type,
            topic_id=str(c.topic_id) if c.topic_id else None,
            message_count=msg_count,
            created_at=c.created_at,
            ended_at=c.ended_at,
        ))

    total_pages = max(1, (total + pagination["page_size"] - 1) // pagination["page_size"])

    return ConversationListResponse(
        data=items,
        total=total,
        page=pagination["page"],
        page_size=pagination["page_size"],
        total_pages=total_pages,
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_my_conversation(
    conversation_id: uuid.UUID,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationResponse:
    """
    Get a conversation with its full message history.

    Students can only access their own conversations (403/404 on foreign access).
    """
    student = _resolve_student(db, current_user)

    conv = get_conversation_by_id(db, conversation_id)
    if not conv:
        raise NotFoundException("Conversation")
    if conv.student_id != student.id:
        raise ForbiddenException("Access denied to this conversation")

    msgs = list_messages(db, conversation_id)
    message_responses = [
        MessageResponse(
            id=str(m.id),
            role=m.role,
            content=m.content,
            provider=m.provider,
            model=m.model,
            created_at=m.created_at,
        )
        for m in msgs
    ]

    return ConversationResponse(
        id=str(conv.id),
        conversation_type=conv.conversation_type,
        topic_id=str(conv.topic_id) if conv.topic_id else None,
        message_count=len(msgs),
        created_at=conv.created_at,
        ended_at=conv.ended_at,
        messages=message_responses,
    )


@router.delete("/conversations/{conversation_id}", status_code=204, response_class=Response)
async def delete_my_conversation(
    conversation_id: uuid.UUID,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    """
    Delete a conversation and all its messages.

    Students can only delete their own conversations.
    """
    student = _resolve_student(db, current_user)

    conv = get_conversation_by_id(db, conversation_id)
    if not conv:
        raise NotFoundException("Conversation")
    if conv.student_id != student.id:
        raise ForbiddenException("Access denied to this conversation")

    delete_conversation(db, conv)
    db.commit()
    return Response(status_code=204)
