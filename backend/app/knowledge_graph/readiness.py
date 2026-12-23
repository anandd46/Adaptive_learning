"""
Phase 9 — Prerequisite Readiness.

Computes a structured PrerequisiteReadiness result for a (student, concept) pair.

DESIGN:
  - Consumes existing Phase 2 StudentTopicMastery data. Does NOT compute
    new mastery scores. Does NOT modify Phase 3 gap detection.
  - Thresholds come from the KnowledgeGraphEdge.required_mastery field
    (engineering default = 0.60) or the config setting.
  - Readiness status uses ReadinessStatus enum from constants.py.

INTEGRATION WITH PHASE 5:
  The function get_prerequisite_mastery_score_from_graph is a drop-in
  replacement for Phase 5's _get_prerequisite_mastery_score. It returns
  a float in [0, 1] representing the fraction of prerequisites satisfied.
  Phase 5's scoring formula remains unchanged.

RESEARCH INTEGRITY:
  'ready=True' means prerequisites are currently above configured thresholds.
  It does NOT guarantee learning success. Wording in responses reflects this.
"""
from __future__ import annotations

import uuid
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.knowledge_graph.constants import (
    DEFAULT_PREREQUISITE_MASTERY_THRESHOLD,
    DEFAULT_READINESS_SCORE_THRESHOLD,
    DEPENDENCY_RELATIONSHIP_TYPES,
    ReadinessStatus,
    RelationshipType,
)
from app.knowledge_graph.repository import get_node, get_edges_for_node
from app.knowledge_graph.schemas import PrerequisiteItem, PrerequisiteReadinessResponse
from app.models.models import StudentTopicMastery, KnowledgeGraphNode

logger = logging.getLogger(__name__)


def _get_mastery_for_concept(
    db: Session,
    student_id: uuid.UUID,
    concept_node: KnowledgeGraphNode,
) -> StudentTopicMastery | None:
    """
    Get mastery record for a student-concept pair.
    If the node links to a Topic, look up that topic's mastery.
    """
    if concept_node.topic_id:
        return (
            db.query(StudentTopicMastery)
            .filter(
                StudentTopicMastery.student_id == student_id,
                StudentTopicMastery.topic_id == concept_node.topic_id,
            )
            .first()
        )
    return None


def compute_prerequisite_readiness(
    db: Session,
    student_id: uuid.UUID,
    concept_node_id: uuid.UUID,
    *,
    readiness_threshold: float = DEFAULT_READINESS_SCORE_THRESHOLD,
) -> PrerequisiteReadinessResponse:
    """
    Compute a learner's prerequisite readiness for a target concept.

    Steps:
      1. Fetch direct prerequisite edges (PREREQUISITE_OF incoming, REQUIRES outgoing).
      2. For each prerequisite, fetch the student's mastery from Phase 2.
      3. Compare mastery to the edge's required_mastery threshold.
      4. Compute readiness_score = satisfied / total.
      5. Classify as READY / PARTIALLY_READY / NOT_READY / NO_PREREQUISITES.

    Args:
        db:                 SQLAlchemy session.
        student_id:         Student UUID.
        concept_node_id:    Target concept node UUID.
        readiness_threshold: Score threshold for READY classification [0,1].

    Returns:
        PrerequisiteReadinessResponse with full breakdown.
    """
    # Fetch the target concept node
    concept_node = get_node(db, concept_node_id)
    if not concept_node:
        from app.core.exceptions import NotFoundException
        raise NotFoundException("Concept", f"Concept {concept_node_id} not found")

    # Find prerequisite edges
    # A→B where A PREREQUISITE_OF B means A is a prereq of B
    # We look for edges where B (concept_node) is the TARGET
    prereq_rel_types = [
        RelationshipType.PREREQUISITE_OF.value,
        RelationshipType.REQUIRES.value,
    ]
    incoming_prereq_edges = get_edges_for_node(
        db, concept_node_id, direction="incoming", relationship_types=prereq_rel_types
    )

    if not incoming_prereq_edges:
        return PrerequisiteReadinessResponse(
            concept_id=str(concept_node_id),
            concept_label=concept_node.label,
            status=ReadinessStatus.NO_PREREQUISITES.value,
            ready=True,
            readiness_score=1.0,
            total_prerequisites=0,
            satisfied_prerequisites=0,
            blocking_prerequisites=[],
            satisfied_prerequisite_items=[],
            missing_mastery_prerequisites=[],
        )

    # Evaluate each prerequisite
    satisfied: list[PrerequisiteItem] = []
    blocking: list[PrerequisiteItem] = []
    missing_mastery: list[PrerequisiteItem] = []

    for edge in incoming_prereq_edges:
        prereq_node = edge.source_node
        if not prereq_node:
            prereq_node = get_node(db, edge.source_node_id)
        if not prereq_node:
            continue

        threshold = edge.required_mastery if edge.required_mastery is not None else DEFAULT_PREREQUISITE_MASTERY_THRESHOLD
        mastery_record = _get_mastery_for_concept(db, student_id, prereq_node)

        if mastery_record is None:
            # No mastery data → treat as not satisfied
            item = PrerequisiteItem(
                concept_id=str(prereq_node.id),
                concept_label=prereq_node.label,
                relationship_type=edge.relationship_type,
                required_mastery_threshold=threshold,
                mastery_score=None,
                mastery_level=None,
                is_satisfied=False,
                status="no_data",
            )
            blocking.append(item)
            missing_mastery.append(item)
        else:
            is_sat = mastery_record.mastery_score >= threshold
            item = PrerequisiteItem(
                concept_id=str(prereq_node.id),
                concept_label=prereq_node.label,
                relationship_type=edge.relationship_type,
                required_mastery_threshold=threshold,
                mastery_score=round(mastery_record.mastery_score, 4),
                mastery_level=mastery_record.mastery_level,
                is_satisfied=is_sat,
                status="satisfied" if is_sat else "below_threshold",
            )
            if is_sat:
                satisfied.append(item)
            else:
                blocking.append(item)

    total = len(incoming_prereq_edges)
    n_satisfied = len(satisfied)
    readiness_score = n_satisfied / total if total > 0 else 1.0

    # Determine status
    if readiness_score >= readiness_threshold:
        status = ReadinessStatus.READY
        ready = True
    elif n_satisfied > 0:
        status = ReadinessStatus.PARTIALLY_READY
        ready = False
    else:
        status = ReadinessStatus.NOT_READY
        ready = False

    return PrerequisiteReadinessResponse(
        concept_id=str(concept_node_id),
        concept_label=concept_node.label,
        status=status.value,
        ready=ready,
        readiness_score=round(readiness_score, 4),
        total_prerequisites=total,
        satisfied_prerequisites=n_satisfied,
        blocking_prerequisites=blocking,
        satisfied_prerequisite_items=satisfied,
        missing_mastery_prerequisites=missing_mastery,
    )


def get_prerequisite_mastery_score_from_graph(
    db: Session,
    student_id: uuid.UUID,
    concept_node_id: uuid.UUID,
) -> float:
    """
    Phase 5 integration hook: returns a float in [0, 1] representing the
    fraction of prerequisites (by count) that the student has satisfied.

    Returns 1.0 if the concept has no prerequisites.

    This function is a drop-in replacement for Phase 5's
    _get_prerequisite_mastery_score that uses the knowledge graph
    instead of the simpler Prerequisite table lookup.

    The underlying scoring formula in Phase 5 (scoring.py) is NOT modified.
    Only the input signal to that formula improves.
    """
    try:
        result = compute_prerequisite_readiness(db, student_id, concept_node_id)
        return result.readiness_score
    except Exception as exc:
        logger.debug(
            "Graph readiness unavailable for concept %s student %s: %s",
            concept_node_id, student_id, exc
        )
        return 1.0  # Conservative fallback: no blocking signal
