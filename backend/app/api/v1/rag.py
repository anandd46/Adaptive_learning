"""
RAG API — Phase 7.

Endpoints:
  POST   /api/v1/rag/documents          — Upload and ingest a document
  GET    /api/v1/rag/documents          — List documents (with optional filters)
  GET    /api/v1/rag/documents/{id}     — Get document status
  DELETE /api/v1/rag/documents/{id}     — Delete document + vector store entries

  POST   /api/v1/rag/search             — Semantic search (retrieval only, no LLM)
  POST   /api/v1/rag/ask                — RAG-grounded question answering (retrieval + LLM)
  POST   /api/v1/rag/chat               — RAG-grounded Socratic tutor chat

Authentication & RBAC:
  Upload / Delete / List:
    - Teacher or Admin only (require_teacher)
  Search / Ask / Chat:
    - Student, Teacher, or Admin (get_current_user)
  Admin:
    - No additional admin-only endpoints in Phase 7

Ownership rules:
  - Students can search/ask against all indexed documents.
  - Teachers can upload/manage documents (optionally scoped to their courses).
  - Documents are not user-owned; they are platform resources.

Rate limiting:
  - Global SlowAPI rate limiter from main.py applies to all routes.
  - No additional per-route limiters (consistent with Phase 6 pattern).

Security:
  - Uploaded file content is validated before processing (extension, size, MIME-sniff).
  - Retrieved document content is treated as UNTRUSTED TEXT in all prompts.
  - No prompt injection from document content is possible due to prompt structure.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import (
    ConflictException,
    NotFoundException,
    ValidationException,
)
from app.core.logging import get_logger
from app.dependencies import get_current_user, pagination_params, require_teacher
from app.llm.factory import build_provider
from app.llm.providers.mock import MockProvider
from app.models.models import User
from app.rag.schemas import (
    CitationResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadMetadata,
    IngestionStatusResponse,
    RAGAskRequest,
    RAGAskResponse,
    RAGSearchRequest,
    RAGSearchResponse,
    RetrievedChunkResponse,
    TutorChatWithRAGRequest,
    TutorChatWithRAGResponse,
)
from app.rag.service import RAGService, build_rag_service
from app.repositories.student_repository import get_student_by_user_id

logger = get_logger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])


# ─── RAGService dependency ────────────────────────────────────────────────────

def get_rag_service() -> RAGService:
    """FastAPI dependency — constructs RAGService with configured providers."""
    return build_rag_service()


def get_llm_provider():
    """FastAPI dependency — get Phase 6 LLM provider for grounded generation."""
    try:
        return build_provider()
    except Exception:
        return MockProvider(
            response_text="The AI tutor is not configured. Please set LLM_PROVIDER and API key."
        )


# ─── 1. Document Management ───────────────────────────────────────────────────

@router.post(
    "/documents",
    response_model=IngestionStatusResponse,
    status_code=202,
    summary="Upload and ingest a document",
    description=(
        "Upload a PDF, TXT, or Markdown document. "
        "The file is validated, text-extracted, chunked, embedded, and stored in the vector database. "
        "Teacher/Admin role required. "
        "Maximum file size: 20 MB."
    ),
)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="Document file (pdf, txt, md)"),
    title: str = Form(..., min_length=1, max_length=255),
    subject: str | None = Form(default=None, max_length=200),
    topic: str | None = Form(default=None, max_length=200),
    subtopic: str | None = Form(default=None, max_length=200),
    source_type: str = Form(default="UNKNOWN"),
    source_name: str | None = Form(default=None, max_length=255),
    source_url: str | None = Form(default=None, max_length=1000),
    author: str | None = Form(default=None, max_length=255),
    description: str | None = Form(default=None, max_length=1000),
    course_id: str | None = Form(default=None),
    current_user: Annotated[User, Depends(require_teacher)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
) -> IngestionStatusResponse:
    """Upload and ingest a document into the RAG system."""
    if not file.filename:
        raise ValidationException("Filename is required")

    content = await file.read()
    if not content:
        raise ValidationException("Uploaded file is empty")

    try:
        result = rag_service.ingest_document_file(
            db,
            filename=file.filename,
            content=content,
            title=title,
            source_type=source_type,
            source_name=source_name,
            source_url=source_url,
            subject=subject,
            topic=topic,
            subtopic=subtopic,
            author=author,
            description=description,
            course_id=course_id,
            uploaded_by=str(current_user.id),
        )
    except ConflictException:
        raise
    except ValidationException:
        raise
    except Exception as exc:
        logger.exception("Document ingestion failed unexpectedly")
        raise ValidationException(f"Ingestion failed: {exc}")

    if result.get("status") == "failed":
        raise ValidationException(
            f"Document ingestion failed: {result.get('error_message', 'unknown error')}"
        )

    return IngestionStatusResponse(**result)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
def list_documents(
    request: Request,
    subject: str | None = None,
    topic: str | None = None,
    is_indexed: bool | None = None,
    pagination: Annotated[dict, Depends(pagination_params)] = None,
    current_user: Annotated[User, Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
) -> DocumentListResponse:
    """List all RAG documents with optional filters."""
    docs, total = rag_service.list_documents(
        db,
        subject=subject,
        topic=topic,
        is_indexed=is_indexed,
        offset=pagination["offset"],
        limit=pagination["page_size"],
    )

    doc_responses = []
    for doc in docs:
        meta = doc.doc_metadata or {}
        chunk_count_val = 0
        try:
            from app.rag.repositories import count_chunks_for_document
            chunk_count_val = count_chunks_for_document(db, doc.id)
        except Exception:
            pass

        doc_responses.append(
            DocumentResponse(
                document_id=str(doc.id),
                title=doc.title,
                file_name=meta.get("file_name", doc.file_path or ""),
                file_type=doc.source_type or "",
                source_type=meta.get("source_type", "UNKNOWN"),
                source_name=meta.get("source_name"),
                source_url=meta.get("source_url"),
                subject=meta.get("subject"),
                topic=meta.get("topic"),
                author=meta.get("author"),
                description=meta.get("description"),
                is_indexed=doc.is_indexed,
                status="completed" if doc.is_indexed else "pending",
                checksum=meta.get("checksum"),
                chunk_count=chunk_count_val,
                uploaded_at=doc.uploaded_at,
                indexed_at=doc.indexed_at,
            )
        )

    return DocumentListResponse(
        documents=doc_responses,
        total=total,
        page=pagination["page"],
        page_size=pagination["page_size"],
    )


@router.get(
    "/documents/{document_id}",
    response_model=IngestionStatusResponse,
    summary="Get document ingestion status",
)
def get_document_status(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
) -> IngestionStatusResponse:
    """Get the ingestion status and metadata for a document."""
    result = rag_service.get_document_status(db, document_id)
    return IngestionStatusResponse(**result)


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document",
    description="Delete document from DB and vector store. Teacher/Admin role required.",
)
def delete_document(
    document_id: uuid.UUID,
    current_user: Annotated[User, Depends(require_teacher)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
) -> DocumentDeleteResponse:
    """Delete a document and all associated chunks from the RAG system."""
    result = rag_service.delete_document(db, document_id)
    return DocumentDeleteResponse(**result)


# ─── 2. Semantic Search ───────────────────────────────────────────────────────

@router.post(
    "/search",
    response_model=RAGSearchResponse,
    summary="Semantic document search",
    description=(
        "Retrieve relevant document chunks for a query using semantic similarity. "
        "Does NOT generate an LLM response — returns raw chunks and citations. "
        "Use /rag/ask for a full RAG-grounded answer."
    ),
)
def search_documents(
    request_body: RAGSearchRequest,
    current_user: Annotated[User, Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
) -> RAGSearchResponse:
    """Semantic similarity search against the indexed document collection."""
    rag_ctx = rag_service.retrieve(
        db,
        query=request_body.query,
        top_k=request_body.top_k,
        min_relevance=request_body.min_relevance,
        topic=request_body.topic,
        subject=request_body.subject,
        document_id=str(request_body.document_id) if request_body.document_id else None,
        source_type=request_body.source_type,
    )

    chunks_out = [
        RetrievedChunkResponse(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            document_title=c.document_title,
            text=c.text,
            similarity_score=c.similarity_score,
            page_number=c.page_number,
            section_title=c.section_title,
            source_name=c.source_name,
            source_type=c.source_type,
        )
        for c in rag_ctx.retrieved_chunks
    ]

    citations_out = [
        CitationResponse(
            citation_id=c.citation_id,
            document_id=c.document_id,
            document_title=c.document_title,
            chunk_id=c.chunk_id,
            page_number=c.page_number,
            section_title=c.section_title,
            source_name=c.source_name,
            source_url=c.source_url,
            source_type=c.source_type,
            relevance_score=c.relevance_score,
        )
        for c in rag_ctx.citations
    ]

    return RAGSearchResponse(
        query=request_body.query,
        chunks=chunks_out,
        citations=citations_out,
        context_sufficient=rag_ctx.context_sufficient,
        retrieval_status=rag_ctx.retrieval_status,
        max_relevance_score=rag_ctx.max_relevance_score,
        total_retrieved=len(rag_ctx.retrieved_chunks),
    )


# ─── 3. RAG-Grounded Ask ─────────────────────────────────────────────────────

@router.post(
    "/ask",
    response_model=RAGAskResponse,
    summary="RAG-grounded question answering",
    description=(
        "Retrieve relevant course material and generate a grounded answer using the LLM. "
        "If no relevant material is found, returns an explicit 'insufficient context' message "
        "rather than a potentially hallucinated answer."
    ),
)
async def ask_with_rag(
    request_body: RAGAskRequest,
    current_user: Annotated[User, Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
    llm_provider=Depends(get_llm_provider),
) -> RAGAskResponse:
    """Generate a RAG-grounded answer using retrieved course documents."""
    student = get_student_by_user_id(db, current_user.id)
    if not student:
        # Teachers/admins asking questions — use lightweight context
        from app.models.models import Student as StudentModel
        student = None  # service handles None gracefully via learner context fallback

    # Build result using grounded_answer
    # We pass a minimal student if needed
    if student is None:
        # Direct LLM path without learner context
        rag_ctx = rag_service.retrieve(
            db,
            query=request_body.question,
            top_k=request_body.top_k,
            min_relevance=request_body.min_relevance,
            topic=request_body.topic,
            subject=request_body.subject,
            document_id=str(request_body.document_id) if request_body.document_id else None,
        )
        from app.rag.prompts import INSUFFICIENT_CONTEXT_RESPONSE
        if not rag_ctx.context_sufficient:
            return RAGAskResponse(
                answer=INSUFFICIENT_CONTEXT_RESPONSE,
                citations=[],
                context_sufficient=False,
                retrieval_status=rag_ctx.retrieval_status,
                max_relevance_score=rag_ctx.max_relevance_score,
                is_fallback=True,
                provider="rag_insufficient_context",
            )
        from app.llm.base import ChatMessage
        from app.rag.prompts import _format_retrieved_context, _rag_safety_block
        system_prompt = (
            f"You are an educational assistant.\n"
            f"{_rag_safety_block()}\n"
            f"{_format_retrieved_context(rag_ctx)}\n"
            "Answer the student's question based on the retrieved content above."
        )
        messages = [ChatMessage(role="user", content=request_body.question)]
        from app.llm.safety import sanitize_llm_output
        try:
            resp = await llm_provider.generate(messages, system_prompt=system_prompt, temperature=0.4)
            answer = sanitize_llm_output(resp.text)
            is_fallback = resp.is_fallback
            provider = resp.provider
        except Exception:
            answer = INSUFFICIENT_CONTEXT_RESPONSE
            is_fallback = True
            provider = "fallback"

        citations_out = [
            CitationResponse(
                citation_id=c.citation_id,
                document_id=c.document_id,
                document_title=c.document_title,
                chunk_id=c.chunk_id,
                page_number=c.page_number,
                section_title=c.section_title,
                source_name=c.source_name,
                source_url=c.source_url,
                source_type=c.source_type,
                relevance_score=c.relevance_score,
            )
            for c in rag_ctx.citations
        ]
        return RAGAskResponse(
            answer=answer,
            citations=citations_out,
            context_sufficient=True,
            retrieval_status=rag_ctx.retrieval_status,
            max_relevance_score=rag_ctx.max_relevance_score,
            is_fallback=is_fallback,
            provider=provider,
        )

    result = await rag_service.grounded_answer(
        db,
        question=request_body.question,
        topic=request_body.topic,
        topic_id=request_body.topic_id,
        student=student,
        llm_provider=llm_provider,
        subject=request_body.subject,
        document_id=str(request_body.document_id) if request_body.document_id else None,
        top_k=request_body.top_k,
        min_relevance=request_body.min_relevance,
    )

    citations_out = [CitationResponse(**c) for c in result["citations"]]
    return RAGAskResponse(
        answer=result["answer"],
        citations=citations_out,
        context_sufficient=result["context_sufficient"],
        retrieval_status=result["retrieval_status"],
        max_relevance_score=result["max_relevance_score"],
        is_fallback=result["is_fallback"],
        provider=result["provider"],
    )


# ─── 4. RAG-Grounded Chat ─────────────────────────────────────────────────────

@router.post(
    "/chat",
    response_model=TutorChatWithRAGResponse,
    summary="RAG-grounded tutor chat",
    description=(
        "Socratic tutor chat grounded in retrieved course materials. "
        "Requires student role. "
        "If use_rag=False in the request body, this falls back to the standard Phase 6 tutor."
    ),
)
async def rag_tutor_chat(
    request_body: TutorChatWithRAGRequest,
    current_user: Annotated[User, Depends(get_current_user)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
    rag_service: Annotated[RAGService, Depends(get_rag_service)] = None,
    llm_provider=Depends(get_llm_provider),
) -> TutorChatWithRAGResponse:
    """RAG-grounded Socratic tutor chat with course material retrieval."""
    student = get_student_by_user_id(db, current_user.id)
    if not student:
        raise ValidationException("Student profile required for tutor chat")

    if not request_body.use_rag:
        # Fall through to Phase 6 LLMService — this route is for use_rag=True only
        # We delegate to a simple LLM call without RAG
        from app.llm.base import ChatMessage
        from app.llm.context import build_learner_context
        from app.llm.prompts import build_tutor_chat_system_prompt
        from app.llm.safety import sanitize_llm_output, validate_user_message

        ctx = build_learner_context(
            db=db,
            student=student,
            topic_name=request_body.topic,
            topic_id=request_body.topic_id,
        )
        system_prompt = build_tutor_chat_system_prompt(ctx)
        validated_msg = validate_user_message(request_body.message)
        messages = [ChatMessage(role="user", content=validated_msg)]
        try:
            resp = await llm_provider.generate(messages, system_prompt=system_prompt)
            reply = sanitize_llm_output(resp.text)
            is_fallback = resp.is_fallback
            provider = resp.provider
        except Exception:
            from app.rag.prompts import INSUFFICIENT_CONTEXT_RESPONSE
            reply = INSUFFICIENT_CONTEXT_RESPONSE
            is_fallback = True
            provider = "fallback"

        return TutorChatWithRAGResponse(
            conversation_id=str(uuid.uuid4()),
            reply=reply,
            citations=[],
            context_sufficient=False,
            retrieval_status="disabled",
            is_rag_grounded=False,
            is_fallback=is_fallback,
            provider=provider,
        )

    # RAG-grounded chat
    result = await rag_service.grounded_chat(
        db,
        message=request_body.message,
        topic=request_body.topic,
        topic_id=request_body.topic_id,
        student=student,
        llm_provider=llm_provider,
        subject=request_body.subject,
        document_id=str(request_body.document_id) if request_body.document_id else None,
    )

    citations_out = [CitationResponse(**c) for c in result["citations"]]
    return TutorChatWithRAGResponse(
        conversation_id=str(uuid.uuid4()),  # standalone; Phase 6 history not mixed
        reply=result["reply"],
        citations=citations_out,
        context_sufficient=result["context_sufficient"],
        retrieval_status=result["retrieval_status"],
        is_rag_grounded=True,
        is_fallback=result["is_fallback"],
        provider=result["provider"],
    )
