"""
RAG Repository — Phase 7.

Data access layer for RAG documents and chunks.
Follows the existing Phase 2–6 repository pattern:
  - Module-level functions (no class wrapper)
  - Injected SQLAlchemy Session
  - UUID coercion helper
  - No business logic — pure data access

Tables used (from app/models/models.py):
  RAGDocument   — rag_documents
  RAGChunk      — rag_chunks

New tables added in Phase 7 migration:
  RAGIngestionJob  — rag_ingestion_jobs
  RAGRetrievalLog  — rag_retrieval_logs
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.models.models import RAGChunk, RAGDocument

logger = get_logger(__name__)


# ─── UUID coercion ────────────────────────────────────────────────────────────

def _to_uuid(val: str | uuid.UUID | None) -> uuid.UUID | None:
    if val is None:
        return None
    if isinstance(val, uuid.UUID):
        return val
    try:
        return uuid.UUID(str(val))
    except (ValueError, AttributeError):
        return None


# ─── RAGDocument CRUD ─────────────────────────────────────────────────────────

def create_document(
    db: Session,
    *,
    title: str,
    file_name: str,
    file_type: str,
    source_type: str = "UNKNOWN",
    source_name: str | None = None,
    source_url: str | None = None,
    subject: str | None = None,
    topic: str | None = None,
    subtopic: str | None = None,
    author: str | None = None,
    description: str | None = None,
    checksum: str | None = None,
    uploaded_by: str | None = None,
    course_id: str | uuid.UUID | None = None,
    file_path: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RAGDocument:
    """Create a new RAG document record."""
    doc_metadata = {
        "source_type": source_type,
        "source_name": source_name,
        "source_url": source_url,
        "subject": subject,
        "topic": topic,
        "subtopic": subtopic,
        "author": author,
        "description": description,
        "checksum": checksum,
        "uploaded_by": uploaded_by,
        "file_name": file_name,
        **(extra_metadata or {}),
    }
    doc = RAGDocument(
        course_id=_to_uuid(course_id),
        title=title,
        source_type=file_type,   # file type in source_type col (existing schema)
        file_path=file_path,
        doc_metadata=doc_metadata,
        is_indexed=False,
    )
    db.add(doc)
    db.flush()
    logger.info("RAGDocument created", extra={"doc_id": str(doc.id), "title": title})
    return doc


def get_document(db: Session, document_id: str | uuid.UUID) -> RAGDocument | None:
    """Retrieve a document by ID."""
    did = _to_uuid(document_id)
    if did is None:
        return None
    return db.query(RAGDocument).filter(RAGDocument.id == did).first()


def get_document_by_checksum(db: Session, checksum: str) -> RAGDocument | None:
    """Find a document by its SHA-256 checksum (duplicate detection)."""
    # We scan indexed documents and compare checksum in Python to stay
    # compatible with both SQLite (tests) and PostgreSQL (production).
    docs = db.query(RAGDocument).filter(RAGDocument.is_indexed == True).all()
    for doc in docs:
        meta = doc.doc_metadata or {}
        if meta.get("checksum") == checksum:
            return doc
    return None


def list_documents(
    db: Session,
    *,
    subject: str | None = None,
    topic: str | None = None,
    source_type: str | None = None,
    is_indexed: bool | None = None,
    offset: int = 0,
    limit: int = 20,
) -> tuple[list[RAGDocument], int]:
    """
    List documents with optional filters.

    Returns (documents, total_count).
    """
    q = db.query(RAGDocument)

    if is_indexed is not None:
        q = q.filter(RAGDocument.is_indexed == is_indexed)

    docs = q.order_by(RAGDocument.uploaded_at.desc()).offset(offset).limit(limit).all()
    total = q.count()
    return docs, total


def mark_document_indexed(
    db: Session,
    document_id: str | uuid.UUID,
    *,
    indexed: bool = True,
) -> RAGDocument | None:
    """Mark a document as indexed (or failed)."""
    doc = get_document(db, document_id)
    if doc:
        doc.is_indexed = indexed
        if indexed:
            doc.indexed_at = datetime.utcnow()
        db.flush()
    return doc


def delete_document(db: Session, document_id: str | uuid.UUID) -> bool:
    """Delete a document and its chunks (cascade)."""
    doc = get_document(db, document_id)
    if not doc:
        return False
    db.delete(doc)
    db.flush()
    logger.info("RAGDocument deleted", extra={"doc_id": str(document_id)})
    return True


# ─── RAGChunk CRUD ────────────────────────────────────────────────────────────

def create_chunk(
    db: Session,
    *,
    document_id: str | uuid.UUID,
    chunk_index: int,
    content: str,
    vector_id: str | None = None,
    chunk_metadata: dict[str, Any] | None = None,
) -> RAGChunk:
    """Create a single chunk record."""
    chunk = RAGChunk(
        document_id=_to_uuid(document_id),
        chunk_index=chunk_index,
        content=content,
        vector_id=vector_id,
        chunk_metadata=chunk_metadata or {},
    )
    db.add(chunk)
    db.flush()
    return chunk


def create_chunks_batch(
    db: Session,
    document_id: str | uuid.UUID,
    chunks_data: list[dict[str, Any]],
) -> list[RAGChunk]:
    """
    Batch create chunk records.

    Each dict in chunks_data must have: chunk_index, content.
    Optional fields: vector_id, chunk_metadata.
    """
    did = _to_uuid(document_id)
    records = []
    for c in chunks_data:
        record = RAGChunk(
            document_id=did,
            chunk_index=c["chunk_index"],
            content=c["content"],
            vector_id=c.get("vector_id"),
            chunk_metadata=c.get("chunk_metadata") or {},
        )
        db.add(record)
        records.append(record)
    db.flush()
    return records


def get_chunks_for_document(
    db: Session, document_id: str | uuid.UUID
) -> list[RAGChunk]:
    """Return all chunks for a document, ordered by chunk_index."""
    did = _to_uuid(document_id)
    return (
        db.query(RAGChunk)
        .filter(RAGChunk.document_id == did)
        .order_by(RAGChunk.chunk_index.asc())
        .all()
    )


def delete_chunks_for_document(db: Session, document_id: str | uuid.UUID) -> int:
    """Delete all chunks for a document. Returns count deleted."""
    did = _to_uuid(document_id)
    count = db.query(RAGChunk).filter(RAGChunk.document_id == did).delete()
    db.flush()
    return count


def get_chunk_by_vector_id(db: Session, vector_id: str) -> RAGChunk | None:
    """Find a chunk by its ChromaDB vector ID."""
    return db.query(RAGChunk).filter(RAGChunk.vector_id == vector_id).first()


def count_chunks_for_document(db: Session, document_id: str | uuid.UUID) -> int:
    """Count indexed chunks for a document."""
    did = _to_uuid(document_id)
    return db.query(RAGChunk).filter(RAGChunk.document_id == did).count()


def build_document_lookup(
    db: Session, document_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """
    Build a dict mapping document_id → metadata dict for a set of document IDs.
    Used by the retrieval engine to enrich search results.
    """
    lookup: dict[str, dict[str, Any]] = {}
    if not document_ids:
        return lookup
    uuids = [_to_uuid(d) for d in document_ids if _to_uuid(d)]
    docs = db.query(RAGDocument).filter(RAGDocument.id.in_(uuids)).all()
    for doc in docs:
        meta = doc.doc_metadata or {}
        lookup[str(doc.id)] = {
            "title": doc.title,
            "source_name": meta.get("source_name"),
            "source_url": meta.get("source_url"),
            "source_type": meta.get("source_type", "UNKNOWN"),
            "subject": meta.get("subject"),
            "topic": meta.get("topic"),
            "subtopic": meta.get("subtopic"),
            "author": meta.get("author"),
            "description": meta.get("description"),
        }
    return lookup
