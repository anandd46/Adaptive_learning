"""
RAG Service — Phase 7.

Public surface:
  RAGService         — main orchestration class
  RAGContext         — strongly-typed retrieval result
  Citation           — source attribution object
  RAGRetrievalStatus — enum-like string literals
  build_rag_service  — factory function

Architecture:
  Educational Documents → Ingestion → Chunking → Embeddings → ChromaDB
  → Semantic Retrieval → Relevance Filtering → Context Assembly
  → Phase 6 LLM → Grounded Response + Citations

The RAG module is strictly a retrieval/context layer.
It does NOT replace the Phase 6 LLM providers.
It does NOT modify mastery, gaps, or recommendations.
"""
from __future__ import annotations

from app.rag.context import RAGContext, Citation, RAGRetrievalStatus
from app.rag.service import RAGService, build_rag_service

__all__ = [
    "RAGService",
    "RAGContext",
    "Citation",
    "RAGRetrievalStatus",
    "build_rag_service",
]
