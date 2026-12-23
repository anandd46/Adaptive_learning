"""
Phase 9 — Knowledge Graph Seeding.

Creates deterministic demo graph data for development and testing.

DEMO DATA DISCLAIMER:
  All relationships created here have source_type=DEMO.
  They represent plausible educational prerequisite orderings for
  Computer Science concepts but are NOT academically validated.
  They must NOT be presented as research-verified prerequisites.

SEED GRAPH:
  CS Fundamentals:
    Python Basics → Functions → Recursion → Algorithms → Dynamic Programming

  Mathematics for ML:
    Statistics → Probability → Machine Learning Basics → Supervised Learning
    Linear Algebra → Machine Learning Basics

  Related concepts:
    Recursion ↔ Dynamic Programming (SIMILAR_TO)
    Statistics ↔ Probability (RELATED_TO)
"""
from __future__ import annotations

import logging
from sqlalchemy.orm import Session

from app.knowledge_graph.constants import ProvenanceSource, RelationshipType
from app.knowledge_graph.repository import create_node, create_edge, find_duplicate_edge, search_nodes
from app.knowledge_graph.validation import validate_no_prerequisite_cycle

logger = logging.getLogger(__name__)


DEMO_CONCEPTS = [
    # CS Fundamentals
    {"label": "Python Basics",        "subject": "Computer Science", "domain": "Programming",         "difficulty_level": "beginner",     "node_type": "CONCEPT"},
    {"label": "Functions",             "subject": "Computer Science", "domain": "Programming",         "difficulty_level": "beginner",     "node_type": "CONCEPT"},
    {"label": "Recursion",             "subject": "Computer Science", "domain": "Algorithms",          "difficulty_level": "intermediate", "node_type": "CONCEPT"},
    {"label": "Algorithms",            "subject": "Computer Science", "domain": "Algorithms",          "difficulty_level": "intermediate", "node_type": "CONCEPT"},
    {"label": "Dynamic Programming",   "subject": "Computer Science", "domain": "Algorithms",          "difficulty_level": "advanced",     "node_type": "CONCEPT"},
    # Mathematics for ML
    {"label": "Statistics",            "subject": "Mathematics",       "domain": "Statistics",          "difficulty_level": "beginner",     "node_type": "CONCEPT"},
    {"label": "Probability",           "subject": "Mathematics",       "domain": "Statistics",          "difficulty_level": "intermediate", "node_type": "CONCEPT"},
    {"label": "Linear Algebra",        "subject": "Mathematics",       "domain": "Linear Algebra",      "difficulty_level": "intermediate", "node_type": "CONCEPT"},
    {"label": "Machine Learning Basics","subject": "AI/ML",            "domain": "Machine Learning",    "difficulty_level": "intermediate", "node_type": "CONCEPT"},
    {"label": "Supervised Learning",   "subject": "AI/ML",            "domain": "Machine Learning",    "difficulty_level": "advanced",     "node_type": "CONCEPT"},
]

DEMO_RELATIONSHIPS = [
    # CS Fundamentals chain
    ("Python Basics",       "Functions",            RelationshipType.PREREQUISITE_OF, 0.60),
    ("Functions",           "Recursion",            RelationshipType.PREREQUISITE_OF, 0.65),
    ("Recursion",           "Algorithms",           RelationshipType.PREREQUISITE_OF, 0.65),
    ("Algorithms",          "Dynamic Programming",  RelationshipType.PREREQUISITE_OF, 0.70),
    # ML prerequisites
    ("Statistics",          "Probability",          RelationshipType.PREREQUISITE_OF, 0.60),
    ("Probability",         "Machine Learning Basics", RelationshipType.PREREQUISITE_OF, 0.65),
    ("Linear Algebra",      "Machine Learning Basics", RelationshipType.PREREQUISITE_OF, 0.65),
    ("Machine Learning Basics", "Supervised Learning", RelationshipType.PREREQUISITE_OF, 0.70),
    # Non-dependency relations
    ("Recursion",           "Dynamic Programming",  RelationshipType.SIMILAR_TO, None),
    ("Statistics",          "Probability",          RelationshipType.RELATED_TO, None),
]


def seed_demo_graph(db: Session, *, force: bool = False) -> dict:
    """
    Create demo knowledge graph data if not already present.

    Args:
        db:    SQLAlchemy session.
        force: If True, attempt to create nodes/edges even if they appear to exist.

    Returns:
        dict with counts of created nodes and edges.
    """
    created_nodes = 0
    created_edges = 0
    skipped_nodes = 0
    skipped_edges = 0

    # ── Create nodes ──────────────────────────────────────────────────────────
    node_map: dict[str, object] = {}

    for concept in DEMO_CONCEPTS:
        label = concept["label"]
        existing = search_nodes(db, label, limit=1)
        # Exact match check
        exact = next((n for n in existing if n.label == label), None)
        if exact and not force:
            node_map[label] = exact
            skipped_nodes += 1
            logger.debug("Demo concept already exists, skipping: %s", label)
            continue

        node = create_node(
            db,
            label=label,
            node_type=concept.get("node_type", "CONCEPT"),
            subject=concept.get("subject"),
            domain=concept.get("domain"),
            difficulty_level=concept.get("difficulty_level"),
            status="active",
            attributes={"source": "DEMO", "note": "Demo data — not academically validated"},
        )
        node_map[label] = node
        created_nodes += 1
        logger.info("Demo concept created: %s", label)

    db.flush()

    # ── Create relationships ───────────────────────────────────────────────────
    for src_label, tgt_label, rel_type, req_mastery in DEMO_RELATIONSHIPS:
        src_node = node_map.get(src_label)
        tgt_node = node_map.get(tgt_label)

        if not src_node or not tgt_node:
            logger.warning("Demo seed: missing node for %s → %s", src_label, tgt_label)
            skipped_edges += 1
            continue

        existing_edge = find_duplicate_edge(
            db, src_node.id, tgt_node.id, rel_type.value
        )
        if existing_edge and not force:
            skipped_edges += 1
            continue

        # Skip cycle check for DEMO data (relationships are pre-validated as acyclic)
        try:
            edge = create_edge(
                db,
                source_node_id=src_node.id,
                target_node_id=tgt_node.id,
                relationship_type=rel_type.value,
                weight=1.0,
                confidence=0.8,
                required_mastery=req_mastery,
                source_type=ProvenanceSource.DEMO.value,
                source_name="Phase 9 Demo Seed",
                source_reference=None,
            )
            created_edges += 1
            logger.info("Demo edge created: %s -[%s]-> %s", src_label, rel_type.value, tgt_label)
        except Exception as exc:
            logger.warning("Failed to create demo edge %s→%s: %s", src_label, tgt_label, exc)
            skipped_edges += 1

    db.commit()

    summary = {
        "created_nodes": created_nodes,
        "skipped_nodes": skipped_nodes,
        "created_edges": created_edges,
        "skipped_edges": skipped_edges,
        "note": "All demo relationships have source_type=DEMO and are not academically validated.",
    }
    logger.info("Demo graph seed complete: %s", summary)
    return summary
