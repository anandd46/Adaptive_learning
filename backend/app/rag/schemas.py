"""
Pydantic v2 schemas — Phase 7 RAG Service API.

All request/response schemas for:
  - Document upload and management
  - Ingestion status
  - RAG search and retrieval
  - RAG-grounded tutor (use_rag extension to Phase 6)
  - Citations

Design conventions:
  - Follows Phase 6 schema patterns (LLMMetadata, LLMResponse style)
  - All string fields have max_length constraints
  - Literal types for bounded enums
  - No Optional without explicit default
  - Source types exactly match safety.py ALLOWED_SOURCE_TYPES
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ─── Source / trust metadata ─────────────────────────────────────────────────

SourceType = Literal[
    "OFFICIAL",
    "ACADEMIC",
    "INSTRUCTOR",
    "TEXTBOOK",
    "COURSE_MATERIAL",
    "USER_UPLOADED",
    "UNKNOWN",
]

DocumentStatus = Literal["pending", "processing", "completed", "failed"]


# ─── Document schemas ─────────────────────────────────────────────────────────

class DocumentUploadMetadata(BaseModel):
    """
    Metadata submitted alongside a document upload.
    All fields are optional; title is the only required field.
    """
    title: str = Field(..., min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=1000)
    subject: str | None = Field(default=None, max_length=200)
    topic: str | None = Field(default=None, max_length=200)
    subtopic: str | None = Field(default=None, max_length=200)
    source_type: SourceType = "UNKNOWN"
    source_name: str | None = Field(default=None, max_length=255)
    source_url: str | None = Field(default=None, max_length=1000)
    author: str | None = Field(default=None, max_length=255)
    course_id: uuid.UUID | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "title": "Introduction to Machine Learning",
                "subject": "Computer Science",
                "topic": "Machine Learning",
                "source_type": "TEXTBOOK",
                "author": "Bishop, C.M.",
            }
        }
    }


class DocumentResponse(BaseModel):
    """Response after document upload or retrieval."""
    document_id: str
    title: str
    file_name: str
    file_type: str
    source_type: str
    source_name: str | None
    source_url: str | None
    subject: str | None
    topic: str | None
    author: str | None
    description: str | None
    is_indexed: bool
    status: DocumentStatus
    checksum: str | None
    chunk_count: int
    uploaded_at: datetime | None
    indexed_at: datetime | None

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    """Paginated list of documents."""
    documents: list[DocumentResponse]
    total: int
    page: int
    page_size: int


class DocumentDeleteResponse(BaseModel):
    """Response after document deletion."""
    document_id: str
    message: str
    chunks_deleted: int


# ─── Ingestion status ─────────────────────────────────────────────────────────

class IngestionStatusResponse(BaseModel):
    """Detailed ingestion status for a document."""
    document_id: str
    title: str
    status: DocumentStatus
    is_indexed: bool
    chunk_count: int
    total_chars: int | None
    pages_found: int | None
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None


# ─── Search / retrieval ───────────────────────────────────────────────────────

class RAGSearchRequest(BaseModel):
    """POST /api/v1/rag/search — semantic search without LLM generation."""
    query: str = Field(..., min_length=1, max_length=2000)
    topic: str | None = Field(default=None, max_length=200)
    subject: str | None = Field(default=None, max_length=200)
    document_id: uuid.UUID | None = None
    source_type: SourceType | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    min_relevance: float = Field(default=0.70, ge=0.0, le=1.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "What is supervised learning?",
                "topic": "Machine Learning",
                "top_k": 5,
                "min_relevance": 0.70,
            }
        }
    }


class CitationResponse(BaseModel):
    """A single source citation."""
    citation_id: int
    document_id: str
    document_title: str
    chunk_id: str
    page_number: int | None
    section_title: str | None
    source_name: str | None
    source_url: str | None
    source_type: str | None
    relevance_score: float


class RetrievedChunkResponse(BaseModel):
    """A single retrieved chunk returned in search results."""
    chunk_id: str
    document_id: str
    document_title: str
    text: str
    similarity_score: float
    page_number: int | None
    section_title: str | None
    source_name: str | None
    source_type: str | None


class RAGSearchResponse(BaseModel):
    """Response from POST /api/v1/rag/search."""
    query: str
    chunks: list[RetrievedChunkResponse]
    citations: list[CitationResponse]
    context_sufficient: bool
    retrieval_status: str
    max_relevance_score: float
    total_retrieved: int


# ─── RAG-grounded ask ─────────────────────────────────────────────────────────

class RAGAskRequest(BaseModel):
    """
    POST /api/v1/rag/ask — RAG-grounded question answering.

    This endpoint retrieves relevant course material, then passes it to
    the Phase 6 LLM provider for a grounded response.
    """
    question: str = Field(..., min_length=1, max_length=2000)
    topic: str = Field(..., min_length=1, max_length=200)
    topic_id: uuid.UUID | None = None
    subject: str | None = Field(default=None, max_length=200)
    document_id: uuid.UUID | None = None
    top_k: int = Field(default=5, ge=1, le=10)
    min_relevance: float = Field(default=0.70, ge=0.0, le=1.0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "Explain gradient descent in supervised learning.",
                "topic": "Machine Learning",
                "top_k": 5,
            }
        }
    }


class RAGAskResponse(BaseModel):
    """Response from POST /api/v1/rag/ask."""
    answer: str
    citations: list[CitationResponse]
    context_sufficient: bool
    retrieval_status: str
    max_relevance_score: float
    is_fallback: bool
    provider: str


# ─── Phase 6 + RAG integration (extended chat) ────────────────────────────────

class TutorChatWithRAGRequest(BaseModel):
    """
    Extends Phase 6 TutorChatRequest with an optional use_rag flag.

    When use_rag=True, the chat endpoint retrieves relevant course material
    and injects it into the LLM prompt before generating a response.
    """
    message: str = Field(..., min_length=1, max_length=4000)
    topic: str = Field(..., min_length=1, max_length=300)
    conversation_id: uuid.UUID | None = None
    topic_id: uuid.UUID | None = None
    use_rag: bool = Field(
        default=False,
        description="If true, retrieve course material and ground the response.",
    )
    subject: str | None = Field(default=None, max_length=200)
    document_id: uuid.UUID | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Explain gradient descent.",
                "topic": "Machine Learning",
                "use_rag": True,
            }
        }
    }


class TutorChatWithRAGResponse(BaseModel):
    """Response from RAG-aware tutor chat."""
    conversation_id: str
    reply: str
    citations: list[CitationResponse]
    context_sufficient: bool
    retrieval_status: str
    is_rag_grounded: bool
    is_fallback: bool
    provider: str
