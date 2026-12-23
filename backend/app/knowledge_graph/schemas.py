"""
Phase 9 — Knowledge Graph Pydantic Schemas.

API request/response schemas for knowledge graph endpoints.
All schemas follow the project's existing conventions:
  - UUID fields as str in API responses
  - success/data wrapper from common.py
  - Strict field validation with clear error messages
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Concept (Node) Schemas ───────────────────────────────────────────────────

class ConceptCreate(BaseModel):
    """Request body for creating a knowledge graph concept/node."""
    label: str = Field(..., min_length=1, max_length=255, description="Concept name/label")
    node_type: str = Field(default="CONCEPT", description="DOMAIN|TOPIC|SUBTOPIC|CONCEPT|SKILL")
    description: str | None = Field(default=None, max_length=2000)
    subject: str | None = Field(default=None, max_length=100, description="Academic subject area")
    domain: str | None = Field(default=None, max_length=100, description="Knowledge domain")
    difficulty_level: str | None = Field(default=None, description="beginner|intermediate|advanced")
    status: str = Field(default="active", description="active|draft|archived")
    topic_id: uuid.UUID | None = Field(default=None, description="Optional link to existing Topic")
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("node_type")
    @classmethod
    def validate_node_type(cls, v: str) -> str:
        from app.knowledge_graph.constants import VALID_NODE_TYPES
        if v not in VALID_NODE_TYPES:
            raise ValueError(f"node_type must be one of: {sorted(VALID_NODE_TYPES)}")
        return v

    @field_validator("difficulty_level")
    @classmethod
    def validate_difficulty(cls, v: str | None) -> str | None:
        if v is not None and v not in ("beginner", "intermediate", "advanced"):
            raise ValueError("difficulty_level must be beginner|intermediate|advanced")
        return v

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        if v not in ("active", "draft", "archived"):
            raise ValueError("status must be active|draft|archived")
        return v


class ConceptUpdate(BaseModel):
    """Request body for updating a concept. All fields optional."""
    label: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    subject: str | None = Field(default=None, max_length=100)
    domain: str | None = Field(default=None, max_length=100)
    difficulty_level: str | None = None
    status: str | None = None
    attributes: dict[str, Any] | None = None

    @field_validator("difficulty_level")
    @classmethod
    def validate_difficulty(cls, v: str | None) -> str | None:
        if v is not None and v not in ("beginner", "intermediate", "advanced"):
            raise ValueError("difficulty_level must be beginner|intermediate|advanced")
        return v

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str | None) -> str | None:
        if v is not None and v not in ("active", "draft", "archived"):
            raise ValueError("status must be active|draft|archived")
        return v


class ConceptResponse(BaseModel):
    """API response for a single knowledge graph concept."""
    id: str
    label: str
    node_type: str
    description: str | None
    subject: str | None
    domain: str | None
    difficulty_level: str | None
    status: str
    topic_id: str | None
    attributes: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}

    @classmethod
    def from_orm_node(cls, node: Any) -> "ConceptResponse":
        return cls(
            id=str(node.id),
            label=node.label,
            node_type=node.node_type,
            description=node.description,
            subject=node.subject,
            domain=node.domain,
            difficulty_level=node.difficulty_level,
            status=node.status,
            topic_id=str(node.topic_id) if node.topic_id else None,
            attributes=node.attributes or {},
            created_at=node.created_at,
            updated_at=node.updated_at,
        )


class ConceptListResponse(BaseModel):
    """Paginated list of concepts."""
    concepts: list[ConceptResponse]
    total: int
    page: int
    page_size: int


# ─── Relationship (Edge) Schemas ──────────────────────────────────────────────

class RelationshipCreate(BaseModel):
    """Request body for creating a graph relationship/edge."""
    source_concept_id: uuid.UUID = Field(..., description="Source node UUID")
    target_concept_id: uuid.UUID = Field(..., description="Target node UUID")
    relationship_type: str = Field(..., description="e.g. PREREQUISITE_OF, RELATED_TO")
    weight: float = Field(default=1.0, ge=0.0, le=1.0,
                          description="Engineering weight [0,1]. Not a causal coefficient.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0,
                              description="Curator confidence [0,1]. Separate from model_probability.")
    required_mastery: float | None = Field(default=0.60, ge=0.0, le=1.0,
                                           description="Required mastery threshold for prereq edges.")
    source_type: str = Field(default="ADMIN",
                             description="Provenance: INSTRUCTOR|COURSE_DESIGN|TEXTBOOK|ADMIN|DEMO|...")
    source_name: str | None = Field(default=None, max_length=255)
    source_reference: str | None = Field(default=None, max_length=500)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("relationship_type")
    @classmethod
    def validate_rel_type(cls, v: str) -> str:
        from app.knowledge_graph.constants import VALID_RELATIONSHIP_TYPES
        if v not in VALID_RELATIONSHIP_TYPES:
            raise ValueError(f"relationship_type must be one of: {sorted(VALID_RELATIONSHIP_TYPES)}")
        return v

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, v: str) -> str:
        from app.knowledge_graph.constants import VALID_PROVENANCE_SOURCES
        if v not in VALID_PROVENANCE_SOURCES:
            raise ValueError(f"source_type must be one of: {sorted(VALID_PROVENANCE_SOURCES)}")
        return v

    @model_validator(mode="after")
    def check_no_self_loop(self) -> "RelationshipCreate":
        if self.source_concept_id == self.target_concept_id:
            raise ValueError(
                "Self-loops are not permitted: source_concept_id must differ from target_concept_id."
            )
        return self


class RelationshipResponse(BaseModel):
    """API response for a single graph relationship."""
    id: str
    source_concept_id: str
    target_concept_id: str
    source_label: str | None = None
    target_label: str | None = None
    relationship_type: str
    weight: float
    confidence: float
    required_mastery: float | None
    source_type: str
    source_name: str | None
    source_reference: str | None
    attributes: dict[str, Any]
    created_at: datetime

    model_config = {"from_attributes": True}

    @classmethod
    def from_orm_edge(cls, edge: Any) -> "RelationshipResponse":
        return cls(
            id=str(edge.id),
            source_concept_id=str(edge.source_node_id),
            target_concept_id=str(edge.target_node_id),
            source_label=edge.source_node.label if edge.source_node else None,
            target_label=edge.target_node.label if edge.target_node else None,
            relationship_type=edge.relationship_type,
            weight=edge.weight,
            confidence=edge.confidence,
            required_mastery=edge.required_mastery,
            source_type=edge.source_type,
            source_name=edge.source_name,
            source_reference=edge.source_reference,
            attributes=edge.attributes or {},
            created_at=edge.created_at,
        )


# ─── Traversal Schemas ────────────────────────────────────────────────────────

class TraversalConceptItem(BaseModel):
    """A concept node returned in a traversal result."""
    concept_id: str
    label: str
    node_type: str
    subject: str | None
    domain: str | None
    difficulty_level: str | None
    depth: int = 0  # Hop distance from the query root


class TraversalRelationshipItem(BaseModel):
    """An edge returned in a traversal result."""
    source_concept_id: str
    target_concept_id: str
    relationship_type: str
    weight: float
    required_mastery: float | None


class TraversalResult(BaseModel):
    """Result of a graph traversal (prerequisites, dependents, ancestors, etc.)."""
    root_concept_id: str
    traversal_type: str  # e.g. "prerequisites", "dependents", "ancestors"
    concepts: list[TraversalConceptItem]
    relationships: list[TraversalRelationshipItem]
    depth_limit: int
    node_limit: int
    truncated: bool = False  # True if traversal was cut short by limits


# ─── Learning Sequence Schema ─────────────────────────────────────────────────

class LearningSequenceRequest(BaseModel):
    """Request a topologically-sorted ordering of concept IDs."""
    concept_ids: list[uuid.UUID] = Field(..., min_length=1, max_length=50)


class LearningSequenceItem(BaseModel):
    """A single step in a graph-ordered learning sequence."""
    order_index: int
    concept_id: str
    label: str
    node_type: str
    subject: str | None
    prerequisites_satisfied: bool = True  # Whether prereqs are in earlier positions


class LearningSequenceResponse(BaseModel):
    """Topologically sorted learning sequence with graph evidence."""
    sequence: list[LearningSequenceItem]
    total_concepts: int
    has_cycle: bool = False
    note: str = (
        "This sequence is derived from the current knowledge graph structure. "
        "It represents a graph-based dependency ordering, not a scientifically "
        "validated optimal learning sequence."
    )


# ─── Prerequisite Readiness Schemas ──────────────────────────────────────────

class PrerequisiteItem(BaseModel):
    """A single prerequisite with learner mastery information."""
    concept_id: str
    concept_label: str
    relationship_type: str
    required_mastery_threshold: float
    mastery_score: float | None = None   # None if student has no mastery data
    mastery_level: str | None = None     # beginner|intermediate|advanced|mastered|not_started
    is_satisfied: bool
    status: str  # "satisfied" | "below_threshold" | "no_data"

    @property
    def is_blocking(self) -> bool:
        return not self.is_satisfied


class PrerequisiteReadinessResponse(BaseModel):
    """
    A learner's prerequisite readiness for a target concept.

    IMPORTANT: "ready=false" means prerequisite readiness is currently
    insufficient based on existing mastery data. It does NOT mean the
    learner can never proceed. Use wording accordingly.
    """
    concept_id: str
    concept_label: str
    status: str  # ReadinessStatus value
    ready: bool
    readiness_score: float  # [0.0, 1.0] — fraction of prerequisites satisfied
    total_prerequisites: int
    satisfied_prerequisites: int
    blocking_prerequisites: list[PrerequisiteItem]
    satisfied_prerequisite_items: list[PrerequisiteItem]
    missing_mastery_prerequisites: list[PrerequisiteItem]
    note: str = (
        "Readiness is computed from the current knowledge graph prerequisite "
        "structure and existing mastery records. Thresholds are configurable "
        "engineering defaults, not scientifically validated cutoffs."
    )


# ─── Graph Visualization Schema ───────────────────────────────────────────────

class GraphNode(BaseModel):
    """A node for frontend graph visualization."""
    id: str
    label: str
    type: str        # node_type
    subject: str | None = None
    domain: str | None = None
    difficulty: str | None = None
    status: str = "active"
    mastery: float | None = None   # injected per-student when available


class GraphEdge(BaseModel):
    """An edge for frontend graph visualization."""
    source: str      # source node id
    target: str      # target node id
    relationship: str  # relationship_type
    weight: float = 1.0


class GraphVisualizationResponse(BaseModel):
    """
    Frontend-friendly graph representation.

    NOTE: This response is intended for Phase 10 frontend visualization.
    The format is designed to be compatible with common graph libraries
    (e.g. D3.js, Cytoscape.js, React Flow).
    """
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    total_nodes: int
    total_edges: int
    truncated: bool = False


# ─── Search Schema ────────────────────────────────────────────────────────────

class ConceptSearchResult(BaseModel):
    """A concept returned in search results."""
    concept_id: str
    label: str
    node_type: str
    subject: str | None
    domain: str | None
    description: str | None
    difficulty_level: str | None


class ConceptSearchResponse(BaseModel):
    """Response for concept search queries."""
    results: list[ConceptSearchResult]
    total: int
    query: str
