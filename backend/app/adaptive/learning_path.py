"""
Adaptive Learning Path Generator — Phase 5.

Produces a prioritised, ordered sequence of (topic, action, difficulty) tuples
representing the student's next learning actions.

PHASE 5 BOUNDARY:
  Phase 5 does NOT implement a full knowledge graph (Phase 9).
  Prerequisite data is read from the existing Prerequisite table via a clean
  abstraction so Phase 9 can transparently extend or replace this logic.

ORDERING RULE (deterministic tie-breaking):
  1. Priority (ascending — 1 is highest)
  2. recommendation_score (descending)
  3. mastery_deficit (descending)
  4. topic_id str (ascending — for stable ordering of ties)
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.models.models import Prerequisite, StudentTopicMastery, Topic

logger = logging.getLogger(__name__)


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class LearningPathItem:
    """
    A single step in a personalized learning path.

    Attributes:
        order_index         — 0-based position in the path.
        topic_id            — UUID of the topic.
        topic_title         — Human-readable topic name.
        action_type         — Learning action (e.g. "remedial_learning").
        difficulty          — "beginner" | "intermediate" | "advanced".
        priority            — Integer 1–5 (1 = highest urgency).
        recommendation_score— Composite score [0, 1].
        reason              — Human-readable reason for this step.
        mastery_score       — Student's current mastery on this topic.
        recommendation_id   — UUID of the linked Recommendation record (may be None).
    """
    order_index: int
    topic_id: uuid.UUID
    topic_title: str
    action_type: str
    difficulty: str
    priority: int
    recommendation_score: float
    reason: str
    mastery_score: float
    recommendation_id: uuid.UUID | None = None


@dataclass
class LearningPath:
    """The complete ordered learning path for a student."""
    student_id: uuid.UUID
    items: list[LearningPathItem] = field(default_factory=list)
    total_items: int = 0
    generated_at: str = ""

    def is_empty(self) -> bool:
        return len(self.items) == 0


# ─── Prerequisite Abstraction ────────────────────────────────────────────────
# Phase 9 extends this with NetworkX-based graph traversal.
# The function signature is unchanged so the Phase 5 engine is NOT modified.

def _get_prerequisite_mastery_score(
    db: Session,
    student_id: uuid.UUID,
    topic_id: uuid.UUID,
) -> float:
    """
    Return the prerequisite readiness score for a (student, topic) pair.

    PHASE 9 INTEGRATION:
      Primary path: looks up the KnowledgeGraphNode linked to this topic_id
      and uses the Phase 9 graph readiness service (readiness.py) which
      respects per-edge required_mastery thresholds.

      Fallback path: if no graph node exists for this topic, falls back to
      the original Prerequisite table heuristic from Phase 5.

    Returns 1.0 (fully ready) if:
      - No graph node or prerequisite entry exists for the topic.
      - A KG lookup error occurs (graceful degradation).

    Returns:
        Float in [0, 1] — fraction of prerequisites satisfied.
    """
    # ── Phase 9 path: use Knowledge Graph readiness ─────────────────────────
    try:
        from app.knowledge_graph.repository import get_all_active_nodes
        from app.knowledge_graph.readiness import get_prerequisite_mastery_score_from_graph
        from app.models.models import KnowledgeGraphNode

        # Find the graph node associated with this topic
        kg_node = (
            db.query(KnowledgeGraphNode)
            .filter(
                KnowledgeGraphNode.topic_id == topic_id,
                KnowledgeGraphNode.status == "active",
            )
            .first()
        )
        if kg_node:
            return get_prerequisite_mastery_score_from_graph(db, student_id, kg_node.id)
    except Exception as exc:
        logger.debug("KG prereq lookup failed for topic %s: %s — using fallback", topic_id, exc)

    # ── Fallback: original Phase 5 Prerequisite table heuristic ─────────────
    prereqs = (
        db.query(Prerequisite)
        .filter(Prerequisite.topic_id == topic_id)
        .all()
    )

    if not prereqs:
        return 1.0     # no prerequisites → fully ready

    scores = []
    for prereq in prereqs:
        mastery = (
            db.query(StudentTopicMastery)
            .filter(
                StudentTopicMastery.student_id == student_id,
                StudentTopicMastery.topic_id == prereq.prerequisite_topic_id,
            )
            .first()
        )
        req_mastery = prereq.required_mastery or 0.60
        if mastery is None:
            scores.append(0.0)
        else:
            # Normalise: 0.0 = not meeting required, 1.0 = meets or exceeds
            scores.append(min(1.0, mastery.mastery_score / req_mastery))

    return sum(scores) / len(scores) if scores else 1.0



# ─── Action Type Mapping ─────────────────────────────────────────────────────

def _infer_action_type(
    mastery_score: float,
    gap_severity: str,
    prerequisite_score: float,
) -> str:
    """
    Infer an appropriate learning action type from the student's state.

    Returns one of:
      remedial_learning   — foundational content, large gap or unmet prerequisites
      review_topic        — revision of existing content
      practice            — targeted practice
      quiz                — assessment / quiz attempt
      advanced_learning   — stretch content for high mastery
    """
    sev = gap_severity.lower()

    if prerequisite_score < 0.50 or sev == "critical":
        return "remedial_learning"
    elif sev in ("high", "medium") or mastery_score < 0.35:
        return "review_topic"
    elif mastery_score < 0.65:
        return "practice"
    elif mastery_score >= 0.85:
        return "advanced_learning"
    else:
        return "quiz"


# ─── Path Generator ──────────────────────────────────────────────────────────

def generate_learning_path(
    db: Session,
    student_id: str | uuid.UUID,
    scored_candidates: list[dict[str, Any]],
    *,
    max_items: int = 10,
) -> LearningPath:
    """
    Convert scored recommendation candidates into an ordered LearningPath.

    Each candidate dict must contain:
      topic_id              (str | UUID)
      topic_title           (str)
      recommendation_score  (float [0,1])
      priority              (int 1–5)
      difficulty            (str)
      mastery_score         (float [0,1])
      gap_severity          (str)
      recommendation_id     (UUID | None)

    The path is:
      1. Filtered to unique topics (first occurrence wins by priority/score).
      2. Supplemented with prerequisite_score from the DB.
      3. Ordered deterministically (priority ASC → score DESC → mastery_deficit DESC → topic_id ASC).
      4. Truncated to max_items.

    Returns:
        LearningPath
    """
    from datetime import datetime, timezone

    sid = uuid.UUID(str(student_id)) if not isinstance(student_id, uuid.UUID) else student_id

    # ── Deduplicate topics ────────────────────────────────────────────────
    seen_topics: set[str] = set()
    unique_candidates: list[dict[str, Any]] = []
    for c in scored_candidates:
        tid = str(c["topic_id"])
        if tid not in seen_topics:
            seen_topics.add(tid)
            unique_candidates.append(c)

    # ── Enrich with prerequisite score ────────────────────────────────────
    for c in unique_candidates:
        try:
            prereq_score = _get_prerequisite_mastery_score(
                db, sid, uuid.UUID(str(c["topic_id"]))
            )
        except Exception:
            prereq_score = 1.0
        c["prerequisite_score"] = prereq_score

    # ── Sort (deterministic) ──────────────────────────────────────────────
    unique_candidates.sort(
        key=lambda c: (
            c.get("priority", 5),
            -c.get("recommendation_score", 0.0),
            -(1.0 - c.get("mastery_score", 0.0)),
            str(c.get("topic_id", "")),
        )
    )

    # ── Build path items ──────────────────────────────────────────────────
    items: list[LearningPathItem] = []
    for idx, c in enumerate(unique_candidates[:max_items]):
        gap_sev = c.get("gap_severity", "none")
        prereq_score = c.get("prerequisite_score", 1.0)
        mastery = c.get("mastery_score", 0.0)
        action = _infer_action_type(mastery, gap_sev, prereq_score)

        reason_parts = []
        if gap_sev in ("high", "critical"):
            reason_parts.append(f"Active knowledge gap (severity: {gap_sev})")
        if prereq_score < 0.80:
            reason_parts.append(f"Prerequisite readiness {prereq_score:.0%}")
        reason_parts.append(f"Mastery: {mastery:.0%}")
        reason = "; ".join(reason_parts) or f"Mastery: {mastery:.0%}"

        try:
            topic_uuid = uuid.UUID(str(c["topic_id"]))
        except ValueError:
            continue

        items.append(LearningPathItem(
            order_index=idx,
            topic_id=topic_uuid,
            topic_title=str(c.get("topic_title", "Unknown Topic")),
            action_type=action,
            difficulty=str(c.get("difficulty", "beginner")),
            priority=int(c.get("priority", 5)),
            recommendation_score=float(c.get("recommendation_score", 0.0)),
            reason=reason,
            mastery_score=float(mastery),
            recommendation_id=c.get("recommendation_id"),
        ))

    logger.info(
        "Generated learning path: student=%s items=%d",
        sid,
        len(items),
    )

    return LearningPath(
        student_id=sid,
        items=items,
        total_items=len(items),
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
