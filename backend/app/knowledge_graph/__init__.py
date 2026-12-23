"""
Phase 9 — Knowledge Graph Service Package.

Provides a structured, traversable, provenance-aware knowledge graph
for educational concepts and their relationships.

Public API:
  from app.knowledge_graph.service import (
      create_concept, get_concept, list_concepts, update_concept, archive_concept,
      create_relationship, get_concept_relationships, delete_relationship,
      get_prerequisites, get_direct_prerequisites, get_dependents, get_related,
      get_learning_sequence, get_concept_readiness, get_graph_visualization,
      search_concepts,
  )
  from app.knowledge_graph.readiness import get_prerequisite_mastery_score_from_graph
"""
