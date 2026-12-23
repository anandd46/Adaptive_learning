"""
Phase 9 — Knowledge Graph Service (Orchestration).

The central service layer. API routes and Phase integrations call this module.
Business logic is here; database calls go through repository.py.
"""
from __future__ import annotations

import uuid
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.knowledge_graph.constants import (
    DEFAULT_MAX_TRAVERSAL_DEPTH,
    DEFAULT_MAX_TRAVERSAL_NODES,
    ConceptStatus,
)
from app.knowledge_graph import repository as repo
from app.knowledge_graph import validation as val
from app.knowledge_graph import traversal as trav
from app.knowledge_graph.readiness import compute_prerequisite_readiness
from app.knowledge_graph.schemas import (
    ConceptCreate,
    ConceptUpdate,
    ConceptResponse,
    ConceptListResponse,
    RelationshipCreate,
    RelationshipResponse,
    TraversalResult,
    LearningSequenceResponse,
    PrerequisiteReadinessResponse,
    GraphVisualizationResponse,
    GraphNode,
    GraphEdge,
    ConceptSearchResponse,
    ConceptSearchResult,
)

logger = logging.getLogger(__name__)


# ─── Concept Management ───────────────────────────────────────────────────────

def create_concept(db: Session, data: ConceptCreate, *, created_by_user_id: uuid.UUID | None = None) -> ConceptResponse:
    """Create a new knowledge graph concept/node."""
    node = repo.create_node(
        db,
        label=data.label,
        node_type=data.node_type,
        description=data.description,
        subject=data.subject,
        domain=data.domain,
        difficulty_level=data.difficulty_level,
        status=data.status,
        topic_id=data.topic_id,
        attributes=data.attributes,
    )
    db.commit()
    db.refresh(node)
    logger.info("Knowledge graph concept created: %s (%s)", node.label, node.id)
    return ConceptResponse.from_orm_node(node)


def get_concept(db: Session, concept_id: uuid.UUID) -> ConceptResponse:
    """Fetch a concept by ID."""
    node = repo.get_node_or_raise(db, concept_id)
    return ConceptResponse.from_orm_node(node)


def list_concepts(
    db: Session,
    *,
    status: str | None = "active",
    node_type: str | None = None,
    subject: str | None = None,
    domain: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> ConceptListResponse:
    """List concepts with optional filters."""
    offset = (page - 1) * page_size
    nodes, total = repo.list_nodes(
        db,
        status=status,
        node_type=node_type,
        subject=subject,
        domain=domain,
        offset=offset,
        limit=page_size,
    )
    return ConceptListResponse(
        concepts=[ConceptResponse.from_orm_node(n) for n in nodes],
        total=total,
        page=page,
        page_size=page_size,
    )


def update_concept(db: Session, concept_id: uuid.UUID, data: ConceptUpdate) -> ConceptResponse:
    """Update an existing concept."""
    node = repo.get_node_or_raise(db, concept_id)
    updates = {k: v for k, v in data.model_dump(exclude_unset=True).items() if v is not None}
    repo.update_node(db, node, updates)
    db.commit()
    db.refresh(node)
    return ConceptResponse.from_orm_node(node)


def archive_concept(db: Session, concept_id: uuid.UUID) -> ConceptResponse:
    """
    Soft-delete a concept by archiving it.
    Does NOT hard-delete because learner mastery records may reference the topic.
    """
    node = repo.get_node_or_raise(db, concept_id)
    node = repo.archive_node(db, node)
    db.commit()
    db.refresh(node)
    logger.info("Concept archived: %s", concept_id)
    return ConceptResponse.from_orm_node(node)


def search_concepts(db: Session, query: str, *, limit: int = 20) -> ConceptSearchResponse:
    """Search concepts by label, subject, domain, or description."""
    nodes = repo.search_nodes(db, query, limit=limit)
    results = [
        ConceptSearchResult(
            concept_id=str(n.id),
            label=n.label,
            node_type=n.node_type,
            subject=n.subject,
            domain=n.domain,
            description=n.description,
            difficulty_level=n.difficulty_level,
        )
        for n in nodes
    ]
    return ConceptSearchResponse(results=results, total=len(results), query=query)


# ─── Relationship Management ──────────────────────────────────────────────────

def create_relationship(
    db: Session,
    data: RelationshipCreate,
    *,
    created_by_user_id: uuid.UUID | None = None,
) -> RelationshipResponse:
    """
    Create a new graph relationship after full validation.

    Validation order:
      1. Relationship type in vocabulary
      2. No self-loop
      3. Both nodes exist
      4. No duplicate edge
      5. No prerequisite cycle (for dependency types)
    """
    val.validate_new_relationship(
        db,
        source_node_id=data.source_concept_id,
        target_node_id=data.target_concept_id,
        relationship_type=data.relationship_type,
    )
    val.validate_weight(data.weight)
    val.validate_confidence(data.confidence)
    val.validate_required_mastery(data.required_mastery)

    edge = repo.create_edge(
        db,
        source_node_id=data.source_concept_id,
        target_node_id=data.target_concept_id,
        relationship_type=data.relationship_type,
        weight=data.weight,
        confidence=data.confidence,
        required_mastery=data.required_mastery,
        source_type=data.source_type,
        source_name=data.source_name,
        source_reference=data.source_reference,
        created_by_user_id=created_by_user_id,
        attributes=data.attributes,
    )
    db.commit()
    db.refresh(edge)

    # Eager-load related nodes for label resolution
    from sqlalchemy.orm import joinedload
    edge = db.query(type(edge)).options(
        joinedload(type(edge).source_node),
        joinedload(type(edge).target_node),
    ).filter(type(edge).id == edge.id).first()

    logger.info(
        "Graph relationship created: %s → %s [%s]",
        data.source_concept_id, data.target_concept_id, data.relationship_type
    )
    return RelationshipResponse.from_orm_edge(edge)


def get_concept_relationships(
    db: Session,
    concept_id: uuid.UUID,
    *,
    direction: str = "both",
    relationship_types: list[str] | None = None,
) -> list[RelationshipResponse]:
    """Get all relationships for a concept (with optional filters)."""
    repo.get_node_or_raise(db, concept_id)  # ensure exists
    edges = repo.get_edges_for_node(
        db, concept_id, direction=direction, relationship_types=relationship_types
    )
    return [RelationshipResponse.from_orm_edge(e) for e in edges]


def delete_relationship(db: Session, relationship_id: uuid.UUID) -> None:
    """Hard-delete a graph relationship."""
    edge = repo.get_edge_or_raise(db, relationship_id)
    repo.delete_edge(db, edge)
    db.commit()
    logger.info("Graph relationship deleted: %s", relationship_id)


# ─── Traversal Operations ─────────────────────────────────────────────────────

def get_prerequisites(
    db: Session,
    concept_id: uuid.UUID,
    *,
    max_depth: int = DEFAULT_MAX_TRAVERSAL_DEPTH,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """Get prerequisite ancestors (multi-hop) for a concept."""
    _clamp_traversal_params(max_depth, max_nodes)
    return trav.get_prerequisite_ancestors(db, concept_id, max_depth=max_depth, max_nodes=max_nodes)


def get_direct_prerequisites(
    db: Session,
    concept_id: uuid.UUID,
    *,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """Get only direct (1-hop) prerequisites."""
    return trav.get_direct_prerequisites(db, concept_id, max_nodes=max_nodes)


def get_dependents(
    db: Session,
    concept_id: uuid.UUID,
    *,
    max_depth: int = 2,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """Get concepts that depend on this concept."""
    _clamp_traversal_params(max_depth, max_nodes)
    return trav.get_dependent_concepts(db, concept_id, max_depth=max_depth, max_nodes=max_nodes)


def get_related(
    db: Session,
    concept_id: uuid.UUID,
    *,
    max_depth: int = 2,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """Get concepts related via non-dependency relationships."""
    _clamp_traversal_params(max_depth, max_nodes)
    return trav.get_related_concepts(db, concept_id, max_depth=max_depth, max_nodes=max_nodes)


def get_learning_sequence(
    db: Session,
    concept_ids: list[uuid.UUID],
) -> LearningSequenceResponse:
    """Return a topologically sorted learning sequence for given concept IDs."""
    return trav.get_learning_sequence(db, concept_ids)


def get_concept_readiness(
    db: Session,
    student_id: uuid.UUID,
    concept_id: uuid.UUID,
) -> PrerequisiteReadinessResponse:
    """Get a student's prerequisite readiness for a concept."""
    return compute_prerequisite_readiness(db, student_id, concept_id)


def get_graph_visualization(
    db: Session,
    *,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
    student_mastery: dict[str, float] | None = None,
) -> GraphVisualizationResponse:
    """
    Return a frontend-friendly graph structure with all active nodes and edges.
    Optionally injects per-student mastery values into node data.
    """
    nodes, total = repo.list_nodes(db, status="active", limit=max_nodes)
    truncated = total > max_nodes

    graph_nodes = []
    for n in nodes:
        mastery = student_mastery.get(str(n.id)) if student_mastery else None
        graph_nodes.append(GraphNode(
            id=str(n.id),
            label=n.label,
            type=n.node_type,
            subject=n.subject,
            domain=n.domain,
            difficulty=n.difficulty_level,
            status=n.status,
            mastery=mastery,
        ))

    node_ids = {str(n.id) for n in nodes}
    all_edges = repo.get_all_edges_for_traversal(db, active_only=True)
    graph_edges = []
    for e in all_edges:
        if str(e.source_node_id) in node_ids and str(e.target_node_id) in node_ids:
            graph_edges.append(GraphEdge(
                source=str(e.source_node_id),
                target=str(e.target_node_id),
                relationship=e.relationship_type,
                weight=e.weight,
            ))

    return GraphVisualizationResponse(
        nodes=graph_nodes,
        edges=graph_edges,
        total_nodes=len(graph_nodes),
        total_edges=len(graph_edges),
        truncated=truncated,
    )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _clamp_traversal_params(max_depth: int, max_nodes: int) -> None:
    """Silently clamp to safety limits rather than raising errors."""
    pass  # Clamping is done in traversal.py via the constants
