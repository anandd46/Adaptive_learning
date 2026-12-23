"""
Phase 9 — Knowledge Graph Repository.

All database CRUD operations for KnowledgeGraphNode and KnowledgeGraphEdge.
No business logic here — just data access.
"""
from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import and_, or_, func
from sqlalchemy.orm import Session, joinedload

from app.models.models import KnowledgeGraphNode, KnowledgeGraphEdge
from app.knowledge_graph.constants import RelationshipType, ConceptStatus


# ─── Node (Concept) CRUD ─────────────────────────────────────────────────────

def create_node(
    db: Session,
    label: str,
    node_type: str,
    *,
    description: str | None = None,
    subject: str | None = None,
    domain: str | None = None,
    difficulty_level: str | None = None,
    status: str = "active",
    topic_id: uuid.UUID | None = None,
    attributes: dict[str, Any] | None = None,
) -> KnowledgeGraphNode:
    """Create and persist a new graph node. Returns the saved node."""
    node = KnowledgeGraphNode(
        label=label,
        node_type=node_type,
        description=description,
        subject=subject,
        domain=domain,
        difficulty_level=difficulty_level,
        status=status,
        topic_id=topic_id,
        attributes=attributes or {},
    )
    db.add(node)
    db.flush()
    db.refresh(node)
    return node


def get_node(db: Session, node_id: uuid.UUID) -> KnowledgeGraphNode | None:
    """Fetch a single node by ID."""
    return db.query(KnowledgeGraphNode).filter(KnowledgeGraphNode.id == node_id).first()


def get_node_or_raise(db: Session, node_id: uuid.UUID) -> KnowledgeGraphNode:
    """Fetch a node or raise NotFoundException."""
    from app.core.exceptions import NotFoundException
    node = get_node(db, node_id)
    if not node:
        raise NotFoundException("Concept", f"Concept {node_id} not found")
    return node


def list_nodes(
    db: Session,
    *,
    status: str | None = "active",
    node_type: str | None = None,
    subject: str | None = None,
    domain: str | None = None,
    offset: int = 0,
    limit: int = 50,
) -> tuple[list[KnowledgeGraphNode], int]:
    """List nodes with optional filters. Returns (nodes, total_count)."""
    q = db.query(KnowledgeGraphNode)
    if status is not None:
        q = q.filter(KnowledgeGraphNode.status == status)
    if node_type:
        q = q.filter(KnowledgeGraphNode.node_type == node_type)
    if subject:
        q = q.filter(KnowledgeGraphNode.subject.ilike(f"%{subject}%"))
    if domain:
        q = q.filter(KnowledgeGraphNode.domain.ilike(f"%{domain}%"))
    total = q.count()
    nodes = q.order_by(KnowledgeGraphNode.label).offset(offset).limit(limit).all()
    return nodes, total


def search_nodes(
    db: Session,
    query: str,
    *,
    status: str = "active",
    limit: int = 20,
) -> list[KnowledgeGraphNode]:
    """Full-text search on label, subject, domain, description."""
    q_lower = f"%{query.lower()}%"
    return (
        db.query(KnowledgeGraphNode)
        .filter(
            KnowledgeGraphNode.status == status,
            or_(
                func.lower(KnowledgeGraphNode.label).like(q_lower),
                func.lower(KnowledgeGraphNode.subject).like(q_lower),
                func.lower(KnowledgeGraphNode.domain).like(q_lower),
                func.lower(KnowledgeGraphNode.description).like(q_lower),
            ),
        )
        .order_by(KnowledgeGraphNode.label)
        .limit(limit)
        .all()
    )


def update_node(
    db: Session,
    node: KnowledgeGraphNode,
    updates: dict[str, Any],
) -> KnowledgeGraphNode:
    """Apply updates dict to a node and persist."""
    for field, value in updates.items():
        if hasattr(node, field) and value is not None:
            setattr(node, field, value)
    db.flush()
    db.refresh(node)
    return node


def archive_node(db: Session, node: KnowledgeGraphNode) -> KnowledgeGraphNode:
    """Soft-delete a node by setting status=archived."""
    node.status = ConceptStatus.ARCHIVED.value
    db.flush()
    return node


def get_node_edge_count(db: Session, node_id: uuid.UUID) -> int:
    """Return total number of edges (in or out) involving this node."""
    return (
        db.query(KnowledgeGraphEdge)
        .filter(
            or_(
                KnowledgeGraphEdge.source_node_id == node_id,
                KnowledgeGraphEdge.target_node_id == node_id,
            )
        )
        .count()
    )


# ─── Edge (Relationship) CRUD ─────────────────────────────────────────────────

def create_edge(
    db: Session,
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
    relationship_type: str,
    *,
    weight: float = 1.0,
    confidence: float = 1.0,
    required_mastery: float | None = 0.60,
    source_type: str = "SYSTEM_SEED",
    source_name: str | None = None,
    source_reference: str | None = None,
    created_by_user_id: uuid.UUID | None = None,
    attributes: dict[str, Any] | None = None,
) -> KnowledgeGraphEdge:
    """Create and persist a new graph edge."""
    edge = KnowledgeGraphEdge(
        source_node_id=source_node_id,
        target_node_id=target_node_id,
        relationship_type=relationship_type,
        weight=weight,
        confidence=confidence,
        required_mastery=required_mastery,
        source_type=source_type,
        source_name=source_name,
        source_reference=source_reference,
        created_by_user_id=created_by_user_id,
        attributes=attributes or {},
    )
    db.add(edge)
    db.flush()
    db.refresh(edge)
    return edge


def get_edge(db: Session, edge_id: uuid.UUID) -> KnowledgeGraphEdge | None:
    return db.query(KnowledgeGraphEdge).filter(KnowledgeGraphEdge.id == edge_id).first()


def get_edge_or_raise(db: Session, edge_id: uuid.UUID) -> KnowledgeGraphEdge:
    from app.core.exceptions import NotFoundException
    edge = get_edge(db, edge_id)
    if not edge:
        raise NotFoundException("Relationship", f"Relationship {edge_id} not found")
    return edge


def find_duplicate_edge(
    db: Session,
    source_node_id: uuid.UUID,
    target_node_id: uuid.UUID,
    relationship_type: str,
) -> KnowledgeGraphEdge | None:
    """Return an existing edge with same (source, target, type), or None."""
    return (
        db.query(KnowledgeGraphEdge)
        .filter(
            KnowledgeGraphEdge.source_node_id == source_node_id,
            KnowledgeGraphEdge.target_node_id == target_node_id,
            KnowledgeGraphEdge.relationship_type == relationship_type,
        )
        .first()
    )


def get_edges_for_node(
    db: Session,
    node_id: uuid.UUID,
    *,
    direction: str = "both",  # "outgoing" | "incoming" | "both"
    relationship_types: list[str] | None = None,
) -> list[KnowledgeGraphEdge]:
    """Get edges connected to a node with optional type filter."""
    q = db.query(KnowledgeGraphEdge).options(
        joinedload(KnowledgeGraphEdge.source_node),
        joinedload(KnowledgeGraphEdge.target_node),
    )
    if direction == "outgoing":
        q = q.filter(KnowledgeGraphEdge.source_node_id == node_id)
    elif direction == "incoming":
        q = q.filter(KnowledgeGraphEdge.target_node_id == node_id)
    else:
        q = q.filter(
            or_(
                KnowledgeGraphEdge.source_node_id == node_id,
                KnowledgeGraphEdge.target_node_id == node_id,
            )
        )
    if relationship_types:
        q = q.filter(KnowledgeGraphEdge.relationship_type.in_(relationship_types))
    return q.all()


def delete_edge(db: Session, edge: KnowledgeGraphEdge) -> None:
    """Hard delete an edge."""
    db.delete(edge)
    db.flush()


def get_all_edges_for_traversal(
    db: Session,
    *,
    active_only: bool = True,
) -> list[KnowledgeGraphEdge]:
    """Load all edges (optionally filtering to active source/target nodes) for in-memory graph."""
    q = db.query(KnowledgeGraphEdge)
    if active_only:
        q = (
            q.join(KnowledgeGraphNode, KnowledgeGraphEdge.source_node_id == KnowledgeGraphNode.id)
            .filter(KnowledgeGraphNode.status == "active")
        )
    return q.all()


def get_all_active_nodes(db: Session) -> list[KnowledgeGraphNode]:
    """Load all active nodes for in-memory graph construction."""
    return (
        db.query(KnowledgeGraphNode)
        .filter(KnowledgeGraphNode.status == "active")
        .all()
    )
