"""
Phase 9 — Knowledge Graph API Router.

Endpoints:
  Public (students):
    GET  /knowledge-graph/concepts             — list active concepts
    GET  /knowledge-graph/concepts/search      — search concepts
    GET  /knowledge-graph/concepts/{id}        — get concept detail
    GET  /knowledge-graph/concepts/{id}/relationships  — get relationships
    GET  /knowledge-graph/concepts/{id}/prerequisites  — BFS ancestor prerequisites
    GET  /knowledge-graph/concepts/{id}/dependents     — BFS dependents
    GET  /knowledge-graph/concepts/{id}/related        — related concepts
    GET  /knowledge-graph/concepts/{id}/path           — prerequisite path to another
    GET  /knowledge-graph/graph                        — full graph visualization
    POST /knowledge-graph/sequence             — learning sequence for concept list

  Student-specific (requires auth):
    GET  /knowledge-graph/students/me/concepts/{id}/readiness  — personal readiness

  Teacher/Admin (write):
    POST   /knowledge-graph/concepts                    — create concept
    PATCH  /knowledge-graph/concepts/{id}               — update concept
    DELETE /knowledge-graph/concepts/{id}               — archive concept
    POST   /knowledge-graph/relationships               — create relationship
    DELETE /knowledge-graph/relationships/{rel_id}      — delete relationship

  Admin only:
    POST   /knowledge-graph/seed                        — seed demo data
"""
from __future__ import annotations

import uuid
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import ForbiddenException
from app.dependencies import (
    get_current_user,
    require_student,
    require_teacher,
    require_admin,
    pagination_params,
)
from app.models import User
from app.models.models import Student
from app.knowledge_graph import service
from app.knowledge_graph.schemas import (
    ConceptCreate,
    ConceptUpdate,
    ConceptResponse,
    ConceptListResponse,
    RelationshipCreate,
    RelationshipResponse,
    TraversalResult,
    LearningSequenceRequest,
    LearningSequenceResponse,
    PrerequisiteReadinessResponse,
    GraphVisualizationResponse,
    ConceptSearchResponse,
)
from app.schemas.common import SuccessResponse
from app.config import get_settings

router = APIRouter(prefix="/knowledge-graph", tags=["knowledge-graph"])
logger = logging.getLogger(__name__)


# ─── Concept Endpoints ────────────────────────────────────────────────────────

@router.get("/concepts", response_model=SuccessResponse[ConceptListResponse])
def list_concepts(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    node_type: str | None = Query(None, description="Filter by node type"),
    subject: str | None = Query(None, description="Filter by subject area"),
    domain: str | None = Query(None, description="Filter by domain"),
    pagination: dict = Depends(pagination_params),
):
    """List active knowledge graph concepts."""
    result = service.list_concepts(
        db,
        status="active",
        node_type=node_type,
        subject=subject,
        domain=domain,
        page=pagination["page"],
        page_size=pagination["page_size"],
    )
    return SuccessResponse(data=result)


@router.get("/concepts/search", response_model=SuccessResponse[ConceptSearchResponse])
def search_concepts(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    query: str = Query(..., min_length=1, description="Search query"),
    limit: int = Query(20, ge=1, le=50),
):
    """Search concepts by name, subject, domain, or description."""
    result = service.search_concepts(db, query, limit=limit)
    return SuccessResponse(data=result)


@router.get("/concepts/{concept_id}", response_model=SuccessResponse[ConceptResponse])
def get_concept(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Get a single concept by ID."""
    result = service.get_concept(db, concept_id)
    return SuccessResponse(data=result)


@router.post("/concepts", response_model=SuccessResponse[ConceptResponse], status_code=201)
def create_concept(
    data: ConceptCreate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_teacher)],
):
    """Create a new knowledge graph concept (teacher/admin only)."""
    result = service.create_concept(db, data, created_by_user_id=current_user.id)
    return SuccessResponse(data=result, message="Concept created successfully")


@router.patch("/concepts/{concept_id}", response_model=SuccessResponse[ConceptResponse])
def update_concept(
    concept_id: uuid.UUID,
    data: ConceptUpdate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_teacher)],
):
    """Update a concept (teacher/admin only)."""
    result = service.update_concept(db, concept_id, data)
    return SuccessResponse(data=result, message="Concept updated successfully")


@router.delete("/concepts/{concept_id}", response_model=SuccessResponse[ConceptResponse])
def archive_concept(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_admin)],
):
    """Archive (soft-delete) a concept (admin only)."""
    result = service.archive_concept(db, concept_id)
    return SuccessResponse(data=result, message="Concept archived")


# ─── Relationship Endpoints ───────────────────────────────────────────────────

@router.get(
    "/concepts/{concept_id}/relationships",
    response_model=SuccessResponse[list[RelationshipResponse]],
)
def get_relationships(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    direction: str = Query("both", description="outgoing|incoming|both"),
    relationship_type: str | None = Query(None, description="Filter by type"),
):
    """Get relationships for a concept."""
    types = [relationship_type] if relationship_type else None
    result = service.get_concept_relationships(
        db, concept_id, direction=direction, relationship_types=types
    )
    return SuccessResponse(data=result)


@router.post("/relationships", response_model=SuccessResponse[RelationshipResponse], status_code=201)
def create_relationship(
    data: RelationshipCreate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_teacher)],
):
    """
    Create a new graph relationship (teacher/admin only).

    Validates: self-loop, existence of both nodes, duplicate, and cycle detection.
    """
    result = service.create_relationship(db, data, created_by_user_id=current_user.id)
    return SuccessResponse(data=result, message="Relationship created successfully")


@router.delete("/relationships/{relationship_id}", status_code=204)
def delete_relationship(
    relationship_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_teacher)],
):
    """Delete a graph relationship (teacher/admin only)."""
    service.delete_relationship(db, relationship_id)


# ─── Traversal Endpoints ──────────────────────────────────────────────────────

@router.get(
    "/concepts/{concept_id}/prerequisites",
    response_model=SuccessResponse[TraversalResult],
)
def get_prerequisites(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    max_depth: int = Query(default=5, ge=1, le=10, description="Maximum traversal depth"),
    max_nodes: int = Query(default=50, ge=1, le=100, description="Maximum nodes to return"),
):
    """Get all prerequisite ancestors for a concept (multi-hop BFS)."""
    settings = get_settings()
    depth = min(max_depth, settings.knowledge_graph_max_depth)
    nodes = min(max_nodes, settings.knowledge_graph_max_nodes)
    result = service.get_prerequisites(db, concept_id, max_depth=depth, max_nodes=nodes)
    return SuccessResponse(data=result)


@router.get(
    "/concepts/{concept_id}/dependents",
    response_model=SuccessResponse[TraversalResult],
)
def get_dependents(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    max_depth: int = Query(default=2, ge=1, le=5),
    max_nodes: int = Query(default=50, ge=1, le=100),
):
    """Get concepts that depend on this concept (downstream traversal)."""
    settings = get_settings()
    depth = min(max_depth, settings.knowledge_graph_max_depth)
    nodes = min(max_nodes, settings.knowledge_graph_max_nodes)
    result = service.get_dependents(db, concept_id, max_depth=depth, max_nodes=nodes)
    return SuccessResponse(data=result)


@router.get(
    "/concepts/{concept_id}/related",
    response_model=SuccessResponse[TraversalResult],
)
def get_related(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    max_depth: int = Query(default=2, ge=1, le=5),
    max_nodes: int = Query(default=30, ge=1, le=100),
):
    """Get concepts related via non-dependency relationships."""
    settings = get_settings()
    depth = min(max_depth, settings.knowledge_graph_max_depth)
    nodes = min(max_nodes, settings.knowledge_graph_max_nodes)
    result = service.get_related(db, concept_id, max_depth=depth, max_nodes=nodes)
    return SuccessResponse(data=result)


@router.get("/graph", response_model=SuccessResponse[GraphVisualizationResponse])
def get_graph_visualization(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    max_nodes: int = Query(default=100, ge=1, le=200),
):
    """
    Return the full graph as nodes+edges for frontend visualization.
    Intended for Phase 10 integration.
    """
    settings = get_settings()
    nodes = min(max_nodes, settings.knowledge_graph_max_nodes)
    result = service.get_graph_visualization(db, max_nodes=nodes)
    return SuccessResponse(data=result)


# ─── Learning Sequence ────────────────────────────────────────────────────────

@router.post("/sequence", response_model=SuccessResponse[LearningSequenceResponse])
def get_learning_sequence(
    data: LearningSequenceRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """
    Return a topologically sorted learning sequence for a list of concept IDs.
    Sequence ordering is derived from knowledge graph prerequisites.
    """
    result = service.get_learning_sequence(db, data.concept_ids)
    return SuccessResponse(data=result)


# ─── Student-Specific ─────────────────────────────────────────────────────────

@router.get(
    "/students/me/concepts/{concept_id}/readiness",
    response_model=SuccessResponse[PrerequisiteReadinessResponse],
)
def get_my_readiness(
    concept_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_student)],
):
    """
    Get the authenticated student's prerequisite readiness for a concept.
    Readiness is based on existing mastery data and graph prerequisites.
    """
    student = db.query(Student).filter(Student.user_id == current_user.id).first()
    if not student:
        from app.core.exceptions import NotFoundException
        raise NotFoundException("Student profile not found")
    result = service.get_concept_readiness(db, student.id, concept_id)
    return SuccessResponse(data=result)


# ─── Admin — Seed ────────────────────────────────────────────────────────────

@router.post("/seed", response_model=SuccessResponse[dict])
def seed_graph(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_admin)],
    force: bool = Query(default=False, description="Force re-creation even if data exists"),
):
    """
    Seed the knowledge graph with demo data (admin only).

    WARNING: All seeded data has source_type=DEMO and is NOT academically validated.
    """
    from app.knowledge_graph.seeding import seed_demo_graph
    result = seed_demo_graph(db, force=force)
    return SuccessResponse(data=result, message="Demo graph seeded successfully")
