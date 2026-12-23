"""
Phase 9 — Knowledge Graph Constants.

Defines the controlled vocabulary for graph relationship types, provenance
source types, concept status, and readiness thresholds.

RESEARCH INTEGRITY:
  - No type implies causality between concepts.
  - "PREREQUISITE_OF A → B" means: A is represented as a prerequisite for B
    in the current knowledge graph. It does NOT assert that mastering A
    scientifically causes success in B.
  - All thresholds are configurable engineering defaults, NOT research-validated.
"""
from __future__ import annotations

from enum import Enum


# ─── Relationship Types ───────────────────────────────────────────────────────

class RelationshipType(str, Enum):
    """
    Controlled vocabulary for knowledge graph edge types.

    Semantics (non-causal — represent structured curriculum modelling):

      PREREQUISITE_OF  — A PREREQUISITE_OF B:
                         A is represented as a prerequisite for studying B.
                         Does NOT assert causality.

      REQUIRES         — B REQUIRES A:
                         Explicit dependency. Stored when semantics differ
                         from PREREQUISITE_OF directionality.

      RELATED_TO       — Bidirectional conceptual proximity.
                         Concepts share vocabulary/content; no dependency.

      PART_OF          — A PART_OF B: A is a component/subdivision of B.

      CONTAINS         — B CONTAINS A: inverse of PART_OF.

      FOLLOWED_BY      — A FOLLOWED_BY B: curriculum ordering without
                         strict mastery dependency.

      SIMILAR_TO       — Structural/pedagogical similarity without dependency.
    """
    PREREQUISITE_OF = "PREREQUISITE_OF"
    REQUIRES = "REQUIRES"
    RELATED_TO = "RELATED_TO"
    PART_OF = "PART_OF"
    CONTAINS = "CONTAINS"
    FOLLOWED_BY = "FOLLOWED_BY"
    SIMILAR_TO = "SIMILAR_TO"


# Dependency-ordering relationships (used for cycle detection + topo sort)
DEPENDENCY_RELATIONSHIP_TYPES: frozenset[RelationshipType] = frozenset({
    RelationshipType.PREREQUISITE_OF,
    RelationshipType.REQUIRES,
    RelationshipType.FOLLOWED_BY,
})

VALID_RELATIONSHIP_TYPES: frozenset[str] = frozenset(r.value for r in RelationshipType)


# ─── Node Types ───────────────────────────────────────────────────────────────

class NodeType(str, Enum):
    """
    Controlled vocabulary for knowledge graph node types.

      DOMAIN    — Top-level academic domain (e.g. "Computer Science")
      TOPIC     — A course topic (may link to Topic ORM via topic_id)
      SUBTOPIC  — A subtopic within a topic
      CONCEPT   — Abstract educational concept (not tied to one course)
      SKILL     — A learnable skill or competency
    """
    DOMAIN = "DOMAIN"
    TOPIC = "TOPIC"
    SUBTOPIC = "SUBTOPIC"
    CONCEPT = "CONCEPT"
    SKILL = "SKILL"


VALID_NODE_TYPES: frozenset[str] = frozenset(n.value for n in NodeType)


# ─── Concept Status ───────────────────────────────────────────────────────────

class ConceptStatus(str, Enum):
    """
    Lifecycle status of a knowledge graph node.

      ACTIVE    — Published and visible to students/teachers.
      DRAFT     — Being authored; not visible to students.
      ARCHIVED  — Soft-deleted; retained for historical records.
                  Excluded from active traversal.
    """
    ACTIVE = "active"
    DRAFT = "draft"
    ARCHIVED = "archived"


# ─── Provenance Source Types ──────────────────────────────────────────────────

class ProvenanceSource(str, Enum):
    """
    Records where a graph relationship originated.

    ENGINEERING NOTE: None of these sources automatically confer academic
    validity. Every relationship is an engineering modelling choice.

      INSTRUCTOR      — Added by a course instructor.
      COURSE_DESIGN   — Based on published course design/syllabus.
      TEXTBOOK        — Based on textbook chapter ordering.
      ACADEMIC_SOURCE — Derived from a published academic source.
      ADMIN           — Added by a platform administrator.
      SYSTEM_SEED     — Created during initial system seeding.
      DEMO            — Demo/example data. NOT validated knowledge.
      IMPORTED        — Bulk-imported from external curriculum data.
    """
    INSTRUCTOR = "INSTRUCTOR"
    COURSE_DESIGN = "COURSE_DESIGN"
    TEXTBOOK = "TEXTBOOK"
    ACADEMIC_SOURCE = "ACADEMIC_SOURCE"
    ADMIN = "ADMIN"
    SYSTEM_SEED = "SYSTEM_SEED"
    DEMO = "DEMO"
    IMPORTED = "IMPORTED"


VALID_PROVENANCE_SOURCES: frozenset[str] = frozenset(p.value for p in ProvenanceSource)


# ─── Readiness Status ─────────────────────────────────────────────────────────

class ReadinessStatus(str, Enum):
    """
    Learner's prerequisite readiness for a target concept.

      READY           — All prerequisites at or above required threshold.
      PARTIALLY_READY — Some prerequisites met; others below threshold.
      NOT_READY       — Most/all prerequisites below threshold.
      NO_PREREQUISITES— No prerequisites defined in graph.
    """
    READY = "READY"
    PARTIALLY_READY = "PARTIALLY_READY"
    NOT_READY = "NOT_READY"
    NO_PREREQUISITES = "NO_PREREQUISITES"


# ─── Engineering Defaults ──────────────────────────────────────────────────────
# CONFIGURABLE ENGINEERING DEFAULTS — NOT empirically validated.
# Override via KNOWLEDGE_GRAPH_* environment variables.

DEFAULT_PREREQUISITE_MASTERY_THRESHOLD: float = 0.60
DEFAULT_READINESS_SCORE_THRESHOLD: float = 0.80
DEFAULT_MAX_TRAVERSAL_DEPTH: int = 5
DEFAULT_MAX_TRAVERSAL_NODES: int = 100
