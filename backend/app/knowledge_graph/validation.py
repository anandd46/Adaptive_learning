"""
Phase 9 — Knowledge Graph Validation.

Graph integrity constraints:
  - Self-loop prevention
  - Duplicate edge prevention
  - Valid relationship type
  - Valid node existence
  - Cycle detection for dependency-type relationships (PREREQUISITE_OF, REQUIRES, FOLLOWED_BY)

DESIGN:
  Cycle detection uses NetworkX DiGraph built from all existing dependency edges.
  Adding a new edge (A → B) would create a cycle if there is already a path B →...→ A.

IMPORTANT:
  Cycles are only rejected for DEPENDENCY_RELATIONSHIP_TYPES.
  RELATED_TO, SIMILAR_TO, etc. are allowed to be bidirectional.
"""
from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from app.core.exceptions import ConflictException, ValidationException
from app.knowledge_graph.constants import (
    DEPENDENCY_RELATIONSHIP_TYPES,
    VALID_RELATIONSHIP_TYPES,
    RelationshipType,
)
from app.knowledge_graph.repository import (
    find_duplicate_edge,
    get_node,
    get_all_edges_for_traversal,
)


def validate_relationship_type(relationship_type: str) -> None:
    """Raise ValidationException if the relationship type is not in controlled vocabulary."""
    if relationship_type not in VALID_RELATIONSHIP_TYPES:
        raise ValidationException(
            f"Invalid relationship_type '{relationship_type}'. "
            f"Must be one of: {sorted(VALID_RELATIONSHIP_TYPES)}"
        )


def validate_no_self_loop(
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
) -> None:
    """Raise ValidationException if source == target (self-loop)."""
    if source_node_id == target_node_id:
        raise ValidationException(
            "Self-loops are not permitted in the knowledge graph. "
            "source_concept_id must differ from target_concept_id."
        )


def validate_nodes_exist(
    db: Session,
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
) -> None:
    """Raise ValidationException if either node does not exist."""
    from app.core.exceptions import NotFoundException
    src = get_node(db, source_node_id)
    if not src:
        raise ValidationException(f"Source concept {source_node_id} does not exist.")
    tgt = get_node(db, target_node_id)
    if not tgt:
        raise ValidationException(f"Target concept {target_node_id} does not exist.")


def validate_no_duplicate_edge(
    db: Session,
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
    relationship_type: str,
) -> None:
    """Raise ConflictException if an identical edge already exists."""
    existing = find_duplicate_edge(db, source_node_id, target_node_id, relationship_type)
    if existing:
        raise ConflictException(
            f"A '{relationship_type}' relationship from {source_node_id} to "
            f"{target_node_id} already exists (id={existing.id})."
        )


def _is_dependency_type(relationship_type: str) -> bool:
    """Return True if this type participates in DAG/cycle enforcement."""
    try:
        rt = RelationshipType(relationship_type)
        return rt in DEPENDENCY_RELATIONSHIP_TYPES
    except ValueError:
        return False


def validate_no_prerequisite_cycle(
    db: Session,
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
    relationship_type: str,
) -> None:
    """
    Detect prerequisite cycles for dependency-type relationships.

    A cycle A → B → ... → A is rejected with HTTP 400 (ValidationException).

    Algorithm:
      1. Load all existing dependency-type edges from DB.
      2. Build an in-memory NetworkX DiGraph.
      3. Add the proposed new edge.
      4. If the graph has a cycle, reject.

    ONLY applies to DEPENDENCY_RELATIONSHIP_TYPES.
    RELATED_TO / SIMILAR_TO are allowed to cycle.
    """
    if not _is_dependency_type(relationship_type):
        return  # Non-dependency types skip cycle check

    try:
        import networkx as nx
    except ImportError:
        # networkx unavailable — skip cycle detection (log warning)
        import logging
        logging.getLogger(__name__).warning(
            "networkx not installed — prerequisite cycle detection is disabled."
        )
        return

    # Build graph from all existing dependency edges
    G = nx.DiGraph()

    all_edges = get_all_edges_for_traversal(db, active_only=False)
    for edge in all_edges:
        if _is_dependency_type(edge.relationship_type):
            G.add_edge(
                str(edge.source_node_id),
                str(edge.target_node_id),
            )

    # Add proposed edge
    src_str = str(source_node_id)
    tgt_str = str(target_node_id)
    G.add_edge(src_str, tgt_str)

    # Check for cycles
    if not nx.is_directed_acyclic_graph(G):
        # Find the cycle path for a better error message
        try:
            cycle = nx.find_cycle(G, orientation="original")
            path = " → ".join(f"{u}→{v}" for u, v, _ in cycle)
            detail = (
                f"Adding this '{relationship_type}' relationship would create a "
                f"prerequisite cycle: {path}. "
                f"Prerequisite relationships must form a Directed Acyclic Graph (DAG)."
            )
        except Exception:
            detail = (
                f"Adding this '{relationship_type}' relationship would create a "
                f"prerequisite cycle. Prerequisite relationships must form a DAG."
            )
        raise ValidationException(detail)


def validate_new_relationship(
    db: Session,
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
    relationship_type: str,
) -> None:
    """
    Run all validation checks for a new graph relationship.
    Raises ValidationException or ConflictException on failure.
    """
    validate_relationship_type(relationship_type)
    validate_no_self_loop(source_node_id, target_node_id)
    validate_nodes_exist(db, source_node_id, target_node_id)
    validate_no_duplicate_edge(db, source_node_id, target_node_id, relationship_type)
    validate_no_prerequisite_cycle(db, source_node_id, target_node_id, relationship_type)


def validate_weight(weight: float) -> None:
    if not (0.0 <= weight <= 1.0):
        raise ValidationException("weight must be in [0.0, 1.0].")


def validate_confidence(confidence: float) -> None:
    if not (0.0 <= confidence <= 1.0):
        raise ValidationException("confidence must be in [0.0, 1.0].")


def validate_required_mastery(required_mastery: float | None) -> None:
    if required_mastery is not None and not (0.0 <= required_mastery <= 1.0):
        raise ValidationException("required_mastery must be in [0.0, 1.0].")
