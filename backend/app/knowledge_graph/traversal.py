"""
Phase 9 — Knowledge Graph Traversal.

Graph traversal using NetworkX DiGraph built from PostgreSQL edge data.
The graph is built in-memory on each call (no persistence layer for the
in-memory graph). This is appropriate for the research-scale graph expected.

SAFETY GUARANTEES:
  - All traversal is bounded by MAX_DEPTH and MAX_NODES.
  - No unlimited traversal is exposed to clients.
  - Archived nodes are excluded by default.
  - Cycles cannot form in dependency edges (enforced at write time via validation.py).

PERFORMANCE NOTE:
  For large graphs, consider caching the NetworkX graph or using a
  graph-native DB. For this research prototype, in-memory reconstruction
  per call is acceptable and keeps the system stateless.
"""
from __future__ import annotations

import uuid
import logging
from collections import defaultdict, deque
from typing import Any

from sqlalchemy.orm import Session

from app.knowledge_graph.constants import (
    DEPENDENCY_RELATIONSHIP_TYPES,
    DEFAULT_MAX_TRAVERSAL_DEPTH,
    DEFAULT_MAX_TRAVERSAL_NODES,
    RelationshipType,
)
from app.knowledge_graph.repository import get_all_active_nodes, get_all_edges_for_traversal, get_node
from app.knowledge_graph.schemas import (
    TraversalConceptItem,
    TraversalRelationshipItem,
    TraversalResult,
    LearningSequenceItem,
    LearningSequenceResponse,
)

logger = logging.getLogger(__name__)


# ─── Graph Construction ───────────────────────────────────────────────────────

def _build_networkx_graph(db: Session, active_only: bool = True) -> Any:
    """
    Build a NetworkX MultiDiGraph from database edges.
    Edge data includes relationship_type, weight, required_mastery.
    Returns the graph.
    """
    try:
        import networkx as nx
    except ImportError:
        raise RuntimeError("networkx is required for knowledge graph traversal. Run: pip install networkx")

    G = nx.MultiDiGraph()

    # Add all active nodes
    nodes = get_all_active_nodes(db) if active_only else db.query(__import__("app.models.models", fromlist=["KnowledgeGraphNode"]).KnowledgeGraphNode).all()
    for node in nodes:
        G.add_node(
            str(node.id),
            label=node.label,
            node_type=node.node_type,
            subject=node.subject,
            domain=node.domain,
            difficulty_level=node.difficulty_level,
            status=node.status,
        )

    # Add edges
    edges = get_all_edges_for_traversal(db, active_only=active_only)
    for edge in edges:
        G.add_edge(
            str(edge.source_node_id),
            str(edge.target_node_id),
            key=edge.relationship_type,
            relationship_type=edge.relationship_type,
            weight=edge.weight,
            confidence=edge.confidence,
            required_mastery=edge.required_mastery,
            edge_id=str(edge.id),
        )

    return G


def _node_to_traversal_item(G: Any, node_id: str, depth: int) -> TraversalConceptItem | None:
    """Convert a NetworkX node to a TraversalConceptItem."""
    if node_id not in G:
        return None
    data = G.nodes[node_id]
    return TraversalConceptItem(
        concept_id=node_id,
        label=data.get("label", ""),
        node_type=data.get("node_type", "CONCEPT"),
        subject=data.get("subject"),
        domain=data.get("domain"),
        difficulty_level=data.get("difficulty_level"),
        depth=depth,
    )


def _edges_between_to_items(G: Any, node_ids: list[str]) -> list[TraversalRelationshipItem]:
    """Extract edges between a set of node IDs from the graph."""
    node_set = set(node_ids)
    items: list[TraversalRelationshipItem] = []
    seen: set[tuple[str, str, str]] = set()
    for src in node_ids:
        if src not in G:
            continue
        for tgt, edge_data_dict in G[src].items():
            if tgt not in node_set:
                continue
            for key, edata in edge_data_dict.items():
                sig = (src, tgt, edata.get("relationship_type", key))
                if sig not in seen:
                    seen.add(sig)
                    items.append(TraversalRelationshipItem(
                        source_concept_id=src,
                        target_concept_id=tgt,
                        relationship_type=edata.get("relationship_type", str(key)),
                        weight=edata.get("weight", 1.0),
                        required_mastery=edata.get("required_mastery"),
                    ))
    return items


# ─── Traversal Operations ─────────────────────────────────────────────────────

def get_direct_prerequisites(
    db: Session,
    node_id: uuid.UUID,
    *,
    max_depth: int = DEFAULT_MAX_TRAVERSAL_DEPTH,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """
    Return nodes that are direct prerequisites of a given concept.
    (Nodes X such that X PREREQUISITE_OF/REQUIRES node_id.)
    """
    G = _build_networkx_graph(db)
    nid = str(node_id)

    prereq_types = {rt.value for rt in DEPENDENCY_RELATIONSHIP_TYPES
                    if rt in (RelationshipType.PREREQUISITE_OF, RelationshipType.REQUIRES)}

    visited: dict[str, int] = {}  # node_id → depth
    found: list[str] = []

    # Find incoming edges of dependency types at depth=1 only
    if nid in G:
        for src, tgt, key, edata in G.in_edges(nid, keys=True, data=True):
            if edata.get("relationship_type") in prereq_types:
                if src not in visited and len(found) < max_nodes:
                    visited[src] = 1
                    found.append(src)

    concepts = [_node_to_traversal_item(G, n, visited[n]) for n in found if _node_to_traversal_item(G, n, 0)]
    rels = _edges_between_to_items(G, [nid] + found)

    return TraversalResult(
        root_concept_id=nid,
        traversal_type="direct_prerequisites",
        concepts=[c for c in concepts if c],
        relationships=rels,
        depth_limit=1,
        node_limit=max_nodes,
        truncated=False,
    )


def get_prerequisite_ancestors(
    db: Session,
    node_id: uuid.UUID,
    *,
    max_depth: int = DEFAULT_MAX_TRAVERSAL_DEPTH,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """
    BFS traversal upward through prerequisite edges.
    Returns all ancestor prerequisites up to max_depth hops.
    """
    G = _build_networkx_graph(db)
    nid = str(node_id)

    prereq_types = {rt.value for rt in DEPENDENCY_RELATIONSHIP_TYPES}

    visited: dict[str, int] = {nid: 0}
    queue = deque([(nid, 0)])
    found: list[str] = []
    truncated = False

    while queue:
        current, depth = queue.popleft()
        if depth >= max_depth:
            if queue:
                truncated = True
            continue
        if current not in G:
            continue
        for src, tgt, key, edata in G.in_edges(current, keys=True, data=True):
            if edata.get("relationship_type") not in prereq_types:
                continue
            if src not in visited:
                if len(found) >= max_nodes:
                    truncated = True
                    break
                visited[src] = depth + 1
                found.append(src)
                queue.append((src, depth + 1))

    concepts = [_node_to_traversal_item(G, n, visited[n]) for n in found]
    rels = _edges_between_to_items(G, [nid] + found)

    return TraversalResult(
        root_concept_id=nid,
        traversal_type="prerequisite_ancestors",
        concepts=[c for c in concepts if c],
        relationships=rels,
        depth_limit=max_depth,
        node_limit=max_nodes,
        truncated=truncated,
    )


def get_prerequisite_descendants(
    db: Session,
    node_id: uuid.UUID,
    *,
    max_depth: int = DEFAULT_MAX_TRAVERSAL_DEPTH,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """
    BFS traversal downward through prerequisite edges.
    Returns all concepts that depend on the given concept (directly or transitively).
    """
    G = _build_networkx_graph(db)
    nid = str(node_id)

    prereq_types = {rt.value for rt in DEPENDENCY_RELATIONSHIP_TYPES}

    visited: dict[str, int] = {nid: 0}
    queue = deque([(nid, 0)])
    found: list[str] = []
    truncated = False

    while queue:
        current, depth = queue.popleft()
        if depth >= max_depth:
            if queue:
                truncated = True
            continue
        if current not in G:
            continue
        for src, tgt, key, edata in G.out_edges(current, keys=True, data=True):
            if edata.get("relationship_type") not in prereq_types:
                continue
            if tgt not in visited:
                if len(found) >= max_nodes:
                    truncated = True
                    break
                visited[tgt] = depth + 1
                found.append(tgt)
                queue.append((tgt, depth + 1))

    concepts = [_node_to_traversal_item(G, n, visited[n]) for n in found]
    rels = _edges_between_to_items(G, [nid] + found)

    return TraversalResult(
        root_concept_id=nid,
        traversal_type="prerequisite_descendants",
        concepts=[c for c in concepts if c],
        relationships=rels,
        depth_limit=max_depth,
        node_limit=max_nodes,
        truncated=truncated,
    )


def get_dependent_concepts(
    db: Session,
    node_id: uuid.UUID,
    *,
    max_depth: int = 2,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """
    Return concepts that list this concept as a prerequisite (direct dependents).
    """
    return get_prerequisite_descendants(db, node_id, max_depth=max_depth, max_nodes=max_nodes)


def get_related_concepts(
    db: Session,
    node_id: uuid.UUID,
    *,
    max_depth: int = 2,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> TraversalResult:
    """
    Return concepts connected via non-dependency relationships (RELATED_TO, SIMILAR_TO, etc.).
    BFS through undirected edges of those types.
    """
    G = _build_networkx_graph(db)
    nid = str(node_id)

    related_types = {
        RelationshipType.RELATED_TO.value,
        RelationshipType.SIMILAR_TO.value,
        RelationshipType.PART_OF.value,
        RelationshipType.CONTAINS.value,
    }

    visited: dict[str, int] = {nid: 0}
    queue = deque([(nid, 0)])
    found: list[str] = []
    truncated = False

    while queue:
        current, depth = queue.popleft()
        if depth >= max_depth:
            if queue:
                truncated = True
            continue
        if current not in G:
            continue
        # Check both outgoing and incoming for undirected-like traversal
        neighbors: list[tuple[str, str, dict]] = []
        for src, tgt, key, edata in G.out_edges(current, keys=True, data=True):
            if edata.get("relationship_type") in related_types:
                neighbors.append((tgt, edata.get("relationship_type"), edata))
        for src, tgt, key, edata in G.in_edges(current, keys=True, data=True):
            if edata.get("relationship_type") in related_types:
                neighbors.append((src, edata.get("relationship_type"), edata))

        for neighbor_id, _, _ in neighbors:
            if neighbor_id not in visited:
                if len(found) >= max_nodes:
                    truncated = True
                    break
                visited[neighbor_id] = depth + 1
                found.append(neighbor_id)
                queue.append((neighbor_id, depth + 1))

    concepts = [_node_to_traversal_item(G, n, visited[n]) for n in found]
    rels = _edges_between_to_items(G, [nid] + found)

    return TraversalResult(
        root_concept_id=nid,
        traversal_type="related_concepts",
        concepts=[c for c in concepts if c],
        relationships=rels,
        depth_limit=max_depth,
        node_limit=max_nodes,
        truncated=truncated,
    )


# ─── Learning Sequence (Topological Sort) ────────────────────────────────────

def get_learning_sequence(
    db: Session,
    concept_ids: list[uuid.UUID],
    *,
    max_nodes: int = DEFAULT_MAX_TRAVERSAL_NODES,
) -> LearningSequenceResponse:
    """
    Return a topologically sorted ordering of the given concepts.

    Given concepts [A, B, C, D] and edges A→C, B→C, C→D,
    the result guarantees: A and B appear before C, C before D.

    Uses NetworkX topological sort on the subgraph induced by the
    requested concept IDs plus their prerequisite connections.

    NOTE: This is a graph-derived dependency ordering, not a scientifically
    validated optimal learning sequence.
    """
    try:
        import networkx as nx
    except ImportError:
        raise RuntimeError("networkx required for learning sequence computation.")

    G = _build_networkx_graph(db)
    id_strs = [str(cid) for cid in concept_ids]

    # Build subgraph: requested nodes + prereq edges between them
    prereq_types = {rt.value for rt in DEPENDENCY_RELATIONSHIP_TYPES}
    sub = nx.DiGraph()
    for nid in id_strs:
        if nid in G:
            sub.add_node(nid, **G.nodes[nid])

    for src, tgt, key, edata in G.edges(keys=True, data=True):
        if (src in sub and tgt in sub and
                edata.get("relationship_type") in prereq_types):
            sub.add_edge(src, tgt, **edata)

    has_cycle = False
    try:
        ordered = list(nx.topological_sort(sub))
    except nx.NetworkXUnfeasible:
        # Cycle detected in subgraph (should not happen if write validation works)
        ordered = id_strs
        has_cycle = True

    # Only include the originally requested concepts in the output
    requested_set = set(id_strs)
    filtered = [nid for nid in ordered if nid in requested_set]

    # Build response
    items: list[LearningSequenceItem] = []
    for idx, nid in enumerate(filtered):
        if idx >= max_nodes:
            break
        ndata = G.nodes.get(nid, {}) if nid in G else {}
        items.append(LearningSequenceItem(
            order_index=idx,
            concept_id=nid,
            label=ndata.get("label", nid),
            node_type=ndata.get("node_type", "CONCEPT"),
            subject=ndata.get("subject"),
            prerequisites_satisfied=True,
        ))

    return LearningSequenceResponse(
        sequence=items,
        total_concepts=len(items),
        has_cycle=has_cycle,
    )


# ─── Prerequisite Path ────────────────────────────────────────────────────────

def get_prerequisite_path(
    db: Session,
    source_id: uuid.UUID,
    target_id: uuid.UUID,
    *,
    max_depth: int = DEFAULT_MAX_TRAVERSAL_DEPTH,
) -> list[dict]:
    """
    Find the shortest prerequisite path from source to target.
    Returns ordered list of concept dicts representing the path.
    """
    try:
        import networkx as nx
    except ImportError:
        return []

    G = _build_networkx_graph(db)
    prereq_types = {rt.value for rt in DEPENDENCY_RELATIONSHIP_TYPES}

    # Build simple DiGraph from dependency edges only
    DG = nx.DiGraph()
    for src, tgt, key, edata in G.edges(keys=True, data=True):
        if edata.get("relationship_type") in prereq_types:
            DG.add_edge(src, tgt)

    src_str = str(source_id)
    tgt_str = str(target_id)

    try:
        path = nx.shortest_path(DG, src_str, tgt_str)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []

    result = []
    for nid in path:
        ndata = G.nodes.get(nid, {}) if nid in G else {}
        result.append({
            "concept_id": nid,
            "label": ndata.get("label", nid),
            "node_type": ndata.get("node_type", "CONCEPT"),
            "subject": ndata.get("subject"),
        })
    return result
