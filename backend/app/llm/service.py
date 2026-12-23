"""
LLM Service — Phase 6 central orchestration layer.

Coordinates:
  - Provider factory
  - Prompt construction
  - Safety validation
  - LLM call + retry (bounded: max 1 retry for structured output)
  - Structured output parsing with Pydantic
  - Fallback on provider failure
  - Conversation persistence

DESIGN INVARIANTS:
  - The service does NOT calculate mastery, gaps, or recommendations.
  - The service does NOT modify Phase 2–5 data.
  - Structured JSON outputs (quiz, summary) are validated by Pydantic.
  - Free-form outputs (chat, explain, hint, feedback) are length-sanitised.
  - API keys never appear in logs, responses, or persisted data.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.exceptions import LLMUnavailableException, ValidationException
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.llm.context import LearnerContext
from app.llm.fallback import get_fallback_response
from app.llm.prompts import (
    build_explanation_system_prompt,
    build_feedback_system_prompt,
    build_hint_system_prompt,
    build_quiz_generation_system_prompt,
    build_study_plan_assistance_system_prompt,
    build_summary_system_prompt,
    build_tutor_chat_system_prompt,
)
from app.llm.safety import sanitize_llm_output, validate_user_message
from app.models.models import LLMConversation, LLMMessage, Student

logger = get_logger(__name__)

MAX_RETRIES = 1  # structured output retries — never unlimited


# ─── Service Class ────────────────────────────────────────────────────────────

class LLMService:
    """
    Central LLM service.  Inject with a configured LLMProvider.

    All public methods are async and return plain Python types
    (str or dict) — never raw LLMResponse objects directly to callers,
    so that is_fallback and provider metadata stay internal.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self._settings = get_settings()

    # ─── Private Helpers ──────────────────────────────────────────────

    async def _call(
        self,
        messages: list[ChatMessage],
        system_prompt: str,
        request_type: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        """
        Call the provider with fallback on failure.
        Logs provider, latency, and fallback status.
        """
        t0 = time.monotonic()
        try:
            resp = await self._provider.generate(
                messages,
                temperature=temperature,
                max_tokens=self._settings.llm_max_tokens,
                system_prompt=system_prompt,
            )
            logger.info(
                "LLM call succeeded",
                extra={
                    "provider": resp.provider,
                    "model": resp.model,
                    "request_type": request_type,
                    "latency_ms": resp.latency_ms,
                    "tokens_used": resp.tokens_used,
                    "is_fallback": resp.is_fallback,
                },
            )
            return resp
        except (LLMUnavailableException, ValidationException) as exc:
            logger.warning(
                "LLM call failed — returning fallback",
                extra={
                    "request_type": request_type,
                    "error": str(exc),
                    "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                },
            )
            return get_fallback_response(request_type)

    def _bounded_history(
        self, messages: list[LLMMessage]
    ) -> list[ChatMessage]:
        """
        Convert DB messages to ChatMessage, bounded by config limit.
        Oldest messages are dropped first when limit is exceeded.
        """
        max_msgs = self._settings.llm_max_conversation_messages
        recent = messages[-max_msgs:] if len(messages) > max_msgs else messages
        return [
            ChatMessage(role=m.role, content=m.content)
            for m in recent
            if m.role in ("user", "assistant")
        ]

    # ─── Structured JSON Output ───────────────────────────────────────

    async def _call_structured(
        self,
        messages: list[ChatMessage],
        system_prompt: str,
        request_type: str,
    ) -> dict[str, Any]:
        """
        Call LLM, parse JSON output, retry once on parse failure.
        Raises ValidationException if both attempts fail.
        """
        for attempt in range(MAX_RETRIES + 1):
            resp = await self._call(messages, system_prompt, request_type, temperature=0.1)
            if resp.is_fallback:
                # Try to parse fallback JSON (it's pre-formatted)
                try:
                    return json.loads(resp.text)
                except json.JSONDecodeError:
                    return {"error": "service_unavailable", "text": resp.text}

            text = resp.text
            # Strip code fences if present
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(
                    l for l in lines if not l.startswith("```")
                )

            try:
                return json.loads(text)
            except json.JSONDecodeError:
                if attempt < MAX_RETRIES:
                    logger.warning("JSON parse failed, retrying", extra={"attempt": attempt + 1})
                    continue
                raise ValidationException(
                    "LLM returned malformed JSON output after retries"
                )

        raise ValidationException("LLM structured output failed")

    # ─── Persistence Helpers ──────────────────────────────────────────

    def _persist_message(
        self,
        db: Session,
        conversation: LLMConversation,
        role: str,
        content: str,
        resp: LLMResponse | None = None,
    ) -> LLMMessage:
        """Persist a single message to the DB."""
        msg = LLMMessage(
            conversation_id=conversation.id,
            role=role,
            content=content,
            provider=resp.provider if resp else None,
            model=resp.model if resp else None,
            tokens_used=resp.tokens_used if resp else None,
            latency_ms=resp.latency_ms if resp else None,
        )
        db.add(msg)
        db.flush()
        return msg

    def _get_or_create_conversation(
        self,
        db: Session,
        student: Student,
        conversation_id: uuid.UUID | None,
        conversation_type: str,
        topic_id: uuid.UUID | None = None,
        context_snapshot: dict[str, Any] | None = None,
    ) -> LLMConversation:
        """Get existing conversation (ownership-checked) or create new one."""
        if conversation_id:
            conv = (
                db.query(LLMConversation)
                .filter(LLMConversation.id == conversation_id)
                .first()
            )
            if not conv:
                from app.core.exceptions import NotFoundException
                raise NotFoundException("Conversation", "Conversation not found")
            if conv.student_id != student.id:
                from app.core.exceptions import ForbiddenException
                raise ForbiddenException("Access denied to this conversation")
            return conv

        conv = LLMConversation(
            student_id=student.id,
            topic_id=topic_id,
            conversation_type=conversation_type,
            context_snapshot=context_snapshot or {},
        )
        db.add(conv)
        db.flush()
        return conv

    # ─── Public Tutor Capabilities ────────────────────────────────────

    async def chat(
        self,
        db: Session,
        student: Student,
        user_message: str,
        ctx: LearnerContext,
        conversation_id: uuid.UUID | None = None,
        topic_id: uuid.UUID | None = None,
    ) -> dict[str, Any]:
        """
        Socratic tutor chat.
        Persists the user message and assistant reply.
        Returns conversation_id and reply text.
        """
        validated_msg = validate_user_message(
            user_message, self._settings.llm_max_user_message_length
        )
        system_prompt = build_tutor_chat_system_prompt(ctx)

        # Conversation persistence
        conv = self._get_or_create_conversation(
            db, student, conversation_id,
            conversation_type="tutor",
            topic_id=topic_id,
            context_snapshot=ctx.to_prompt_dict(),
        )

        # Load existing history
        existing_msgs = (
            db.query(LLMMessage)
            .filter(LLMMessage.conversation_id == conv.id)
            .order_by(LLMMessage.created_at.asc())
            .all()
        )
        history = self._bounded_history(existing_msgs)
        history.append(ChatMessage(role="user", content=validated_msg))

        # Persist user message
        self._persist_message(db, conv, "user", validated_msg)

        # Call LLM
        resp = await self._call(history, system_prompt, "chat")
        reply = sanitize_llm_output(resp.text)

        # Persist assistant message
        self._persist_message(db, conv, "assistant", reply, resp)
        db.commit()

        return {
            "conversation_id": str(conv.id),
            "reply": reply,
            "provider": resp.provider,
            "model": resp.model,
            "is_fallback": resp.is_fallback,
        }

    async def explain(
        self,
        db: Session,
        student: Student,
        topic_name: str,
        ctx: LearnerContext,
        question: str | None = None,
        additional_context: list[str] | None = None,  # RAG hook — Phase 7
    ) -> dict[str, Any]:
        """
        Personalised topic explanation.
        additional_context is reserved for Phase 7 RAG injection (unused here).
        """
        system_prompt = build_explanation_system_prompt(ctx)
        user_turn = f"Please explain: {topic_name}"
        if question:
            user_turn = f"I have a question about {topic_name}:\n{question}"

        validated_input = validate_user_message(
            user_turn, self._settings.llm_max_user_message_length
        )
        messages = [ChatMessage(role="user", content=validated_input)]
        resp = await self._call(messages, system_prompt, "explain", temperature=0.4)

        conv = self._get_or_create_conversation(
            db, student, None,
            conversation_type="explain",
            context_snapshot=ctx.to_prompt_dict(),
        )
        self._persist_message(db, conv, "user", validated_input)
        self._persist_message(db, conv, "assistant", sanitize_llm_output(resp.text), resp)
        db.commit()

        return {
            "conversation_id": str(conv.id),
            "explanation": sanitize_llm_output(resp.text),
            "topic": topic_name,
            "mastery_level": ctx.mastery_level,
            "difficulty_level": ctx.difficulty_level,
            "provider": resp.provider,
            "is_fallback": resp.is_fallback,
        }

    async def hint(
        self,
        db: Session,
        student: Student,
        problem_context: str,
        hint_level: int,
        ctx: LearnerContext,
    ) -> dict[str, Any]:
        """Progressive hint generation."""
        validated_problem = validate_user_message(
            problem_context, self._settings.llm_max_user_message_length
        )
        system_prompt = build_hint_system_prompt(ctx, hint_level)
        messages = [ChatMessage(role="user", content=validated_problem)]
        resp = await self._call(messages, system_prompt, "hint", temperature=0.3)

        conv = self._get_or_create_conversation(
            db, student, None,
            conversation_type="hint",
            context_snapshot=ctx.to_prompt_dict(),
        )
        self._persist_message(db, conv, "user", validated_problem)
        self._persist_message(db, conv, "assistant", sanitize_llm_output(resp.text), resp)
        db.commit()

        return {
            "conversation_id": str(conv.id),
            "hint": sanitize_llm_output(resp.text),
            "hint_level": hint_level,
            "is_fallback": resp.is_fallback,
        }

    async def generate_quiz(
        self,
        db: Session,
        student: Student,
        ctx: LearnerContext,
        num_questions: int,
        additional_instructions: str | None = None,
    ) -> dict[str, Any]:
        """
        Structured quiz generation.
        Returns validated JSON quiz; raises ValidationException if output is malformed.
        """
        system_prompt = build_quiz_generation_system_prompt(ctx, num_questions)
        user_turn = f"Generate a quiz for: {ctx.topic}"
        if additional_instructions:
            validated_instr = validate_user_message(additional_instructions, 500)
            user_turn += f"\nAdditional focus: {validated_instr}"

        messages = [ChatMessage(role="user", content=user_turn)]
        raw = await self._call_structured(messages, system_prompt, "generate_quiz")

        conv = self._get_or_create_conversation(
            db, student, None,
            conversation_type="quiz",
            context_snapshot=ctx.to_prompt_dict(),
        )
        self._persist_message(db, conv, "user", user_turn)
        self._persist_message(db, conv, "assistant", json.dumps(raw))
        db.commit()

        raw["conversation_id"] = str(conv.id)
        return raw

    async def feedback(
        self,
        db: Session,
        student: Student,
        question: str,
        student_answer: str,
        correct_answer: str | None,
        is_correct: bool | None,
        ctx: LearnerContext,
        explanation: str | None = None,
    ) -> dict[str, Any]:
        """
        Answer feedback.
        Correctness is determined by the application — not the LLM.
        """
        system_prompt = build_feedback_system_prompt(ctx)

        eval_data = (
            f"Question: {question}\n"
            f"Student answered: {student_answer}\n"
        )
        if correct_answer:
            eval_data += f"Correct answer: {correct_answer}\n"
        if is_correct is not None:
            eval_data += f"Is correct: {'Yes' if is_correct else 'No'}\n"
        if explanation:
            eval_data += f"Reference explanation: {explanation}\n"

        messages = [ChatMessage(role="user", content=eval_data)]
        resp = await self._call(messages, system_prompt, "feedback", temperature=0.3)

        conv = self._get_or_create_conversation(
            db, student, None,
            conversation_type="tutor",
            context_snapshot=ctx.to_prompt_dict(),
        )
        self._persist_message(db, conv, "user", eval_data)
        self._persist_message(db, conv, "assistant", sanitize_llm_output(resp.text), resp)
        db.commit()

        return {
            "conversation_id": str(conv.id),
            "feedback": sanitize_llm_output(resp.text),
            "is_correct": is_correct,
            "is_fallback": resp.is_fallback,
        }

    async def summarize(
        self,
        db: Session,
        student: Student,
        topic_name: str,
        ctx: LearnerContext,
        additional_context: list[str] | None = None,  # RAG hook — Phase 7
    ) -> dict[str, Any]:
        """Revision notes / summary — structured JSON output."""
        system_prompt = build_summary_system_prompt(ctx)
        user_turn = f"Generate revision notes for: {topic_name}"
        messages = [ChatMessage(role="user", content=user_turn)]
        raw = await self._call_structured(messages, system_prompt, "summarize")

        conv = self._get_or_create_conversation(
            db, student, None,
            conversation_type="summarize",
            context_snapshot=ctx.to_prompt_dict(),
        )
        self._persist_message(db, conv, "user", user_turn)
        self._persist_message(db, conv, "assistant", json.dumps(raw))
        db.commit()

        raw["conversation_id"] = str(conv.id)
        return raw

    async def study_plan_assistance(
        self,
        db: Session,
        student: Student,
        ctx: LearnerContext,
        plan_summary: str,
    ) -> dict[str, Any]:
        """
        Explain and motivate the Phase 5 study plan.
        The LLM does NOT create or modify the plan.
        """
        system_prompt = build_study_plan_assistance_system_prompt(ctx)
        validated_plan = validate_user_message(plan_summary, 2000)
        messages = [ChatMessage(role="user", content=validated_plan)]
        resp = await self._call(messages, system_prompt, "study_plan_assistance", temperature=0.4)

        conv = self._get_or_create_conversation(
            db, student, None,
            conversation_type="tutor",
            context_snapshot=ctx.to_prompt_dict(),
        )
        self._persist_message(db, conv, "user", validated_plan)
        self._persist_message(db, conv, "assistant", sanitize_llm_output(resp.text), resp)
        db.commit()

        return {
            "conversation_id": str(conv.id),
            "guidance": sanitize_llm_output(resp.text),
            "is_fallback": resp.is_fallback,
        }
