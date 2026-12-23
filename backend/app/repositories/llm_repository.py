"""
LLM Repository — data access layer for conversation and message operations.

Follows the same pattern as Phase 2-5 repositories:
  - Module-level functions (not class-based)
  - Explicit session injection (db: Session)
  - _to_uuid() coercion helper
  - No business logic — only DB reads/writes
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.models.models import LLMConversation, LLMMessage


def _to_uuid(val: str | uuid.UUID) -> uuid.UUID:
    """Coerce str or UUID to uuid.UUID for SQLAlchemy queries."""
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


# ─── Conversations ────────────────────────────────────────────────────────────

def create_conversation(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    conversation_type: str = "tutor",
    topic_id: str | uuid.UUID | None = None,
    context_snapshot: dict[str, Any] | None = None,
) -> LLMConversation:
    """Create and persist a new LLMConversation record."""
    conv = LLMConversation(
        student_id=_to_uuid(student_id),
        topic_id=_to_uuid(topic_id) if topic_id else None,
        conversation_type=conversation_type,
        context_snapshot=context_snapshot or {},
    )
    db.add(conv)
    db.flush()
    return conv


def get_conversation(
    db: Session,
    conversation_id: str | uuid.UUID,
    student_id: str | uuid.UUID,
) -> LLMConversation | None:
    """
    Return a conversation if it exists and belongs to the given student.
    Returns None if not found (caller should raise 404) or ownership fails (raise 403).
    """
    return (
        db.query(LLMConversation)
        .filter(
            LLMConversation.id == _to_uuid(conversation_id),
            LLMConversation.student_id == _to_uuid(student_id),
        )
        .first()
    )


def get_conversation_by_id(
    db: Session, conversation_id: str | uuid.UUID
) -> LLMConversation | None:
    """Fetch a conversation by ID without student filter (for ownership checks)."""
    return (
        db.query(LLMConversation)
        .filter(LLMConversation.id == _to_uuid(conversation_id))
        .first()
    )


def list_conversations(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    offset: int = 0,
    limit: int = 20,
) -> list[LLMConversation]:
    """Return paginated conversations for a student, newest first."""
    return (
        db.query(LLMConversation)
        .filter(LLMConversation.student_id == _to_uuid(student_id))
        .order_by(LLMConversation.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def count_conversations(db: Session, student_id: str | uuid.UUID) -> int:
    """Count total conversations for a student."""
    return (
        db.query(LLMConversation)
        .filter(LLMConversation.student_id == _to_uuid(student_id))
        .count()
    )


def close_conversation(
    db: Session, conversation: LLMConversation
) -> LLMConversation:
    """Mark a conversation as ended."""
    conversation.ended_at = datetime.now(tz=timezone.utc)
    db.flush()
    return conversation


def delete_conversation(
    db: Session, conversation: LLMConversation
) -> None:
    """Delete a conversation and all its messages (cascade)."""
    db.delete(conversation)
    db.flush()


# ─── Messages ─────────────────────────────────────────────────────────────────

def create_message(
    db: Session,
    conversation_id: str | uuid.UUID,
    role: str,
    content: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    tokens_used: int | None = None,
    latency_ms: float | None = None,
) -> LLMMessage:
    """Persist a single LLMMessage record."""
    msg = LLMMessage(
        conversation_id=_to_uuid(conversation_id),
        role=role,
        content=content,
        provider=provider,
        model=model,
        tokens_used=tokens_used,
        latency_ms=latency_ms,
    )
    db.add(msg)
    db.flush()
    return msg


def list_messages(
    db: Session,
    conversation_id: str | uuid.UUID,
    *,
    limit: int | None = None,
) -> list[LLMMessage]:
    """
    Return messages for a conversation in chronological order.
    Pass limit to fetch only the N most recent messages.
    """
    q = (
        db.query(LLMMessage)
        .filter(LLMMessage.conversation_id == _to_uuid(conversation_id))
        .order_by(LLMMessage.created_at.asc())
    )
    if limit:
        # For history bounding: fetch last N via subquery trick or Python slice
        msgs = q.all()
        return msgs[-limit:]
    return q.all()
