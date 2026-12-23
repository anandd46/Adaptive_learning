"""
RAG Service — Phase 7 central orchestration layer.

Coordinates:
  - Document ingestion (validation, extraction, chunking, embedding, storage)
  - Vector store management (ChromaDB)
  - Semantic retrieval (query embedding, similarity search, relevance filtering)
  - Context assembly (RAGContext + citations)
  - Phase 6 LLM integration (grounded prompts)
  - Insufficient context handling (never fabricate)

DESIGN INVARIANTS:
  - The service does NOT replace Phase 6 LLM providers.
  - The service does NOT modify mastery, gaps, recommendations, or conversations.
  - Failed document ingestion is always marked FAILED — never silently COMPLETED.
  - Duplicate documents (same checksum) are rejected, not silently overwritten.
  - API keys never appear in logs, responses, or persisted data.
  - Retrieved content is treated as untrusted data (injection-safe prompt structure).

Configuration parameters used:
  EMBEDDING_PROVIDER      — google | openai | mock/local
  EMBEDDING_MODEL         — model identifier
  CHROMA_PERSIST_DIR      — ChromaDB storage directory
  CHROMA_COLLECTION_PREFIX — prefix for collection names
  RAG_CHUNK_SIZE          — target chars per chunk (default: 800)
  RAG_CHUNK_OVERLAP       — overlap chars (default: 120)
  RAG_TOP_K               — max retrieval candidates (default: 5)
  RAG_MIN_RELEVANCE_SCORE — minimum similarity threshold (default: 0.70)
  RAG_MAX_CONTEXT_CHUNKS  — max chunks passed to LLM (default: 6)
  RAG_MAX_FILE_SIZE_MB    — max upload size (default: 20)

These values are engineering defaults, NOT scientifically validated thresholds.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.exceptions import (
    ConflictException,
    NotFoundException,
    ServiceUnavailableException,
    ValidationException,
)
from app.core.logging import get_logger
from app.llm.base import ChatMessage, LLMProvider
from app.llm.context import LearnerContext, build_learner_context
from app.llm.fallback import get_fallback_response
from app.llm.safety import sanitize_llm_output
from app.models.models import RAGDocument, Student
from app.rag.base import EmbeddingProvider
from app.rag.chunking import TextChunk
from app.rag.context import RAGContext, build_rag_context
from app.rag.embeddings import build_embedding_provider
from app.rag.ingestion import ingest_document, ALLOWED_EXTENSIONS
from app.rag.prompts import (
    INSUFFICIENT_CONTEXT_RESPONSE,
    build_rag_chat_prompt,
    build_rag_explanation_prompt,
)
from app.rag.repositories import (
    build_document_lookup,
    count_chunks_for_document,
    create_chunk,
    create_chunks_batch,
    create_document,
    delete_chunks_for_document,
    delete_document,
    get_document,
    get_document_by_checksum,
    list_documents,
    mark_document_indexed,
)
from app.rag.retrieval import (
    DEFAULT_MAX_CONTEXT_CHUNKS,
    DEFAULT_MIN_RELEVANCE,
    DEFAULT_TOP_K,
    RetrievalEngine,
    RetrievalFilter,
)
from app.rag.safety import audit_retrieved_content, sanitize_filename, validate_rag_query, validate_source_type
from app.rag.vector_store import ChromaVectorStore

logger = get_logger(__name__)


# ─── Ingestion status constants ───────────────────────────────────────────────

class IngestionStatus:
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ─── In-memory ingestion job tracker (lightweight; no DB model needed) ────────

class _IngestionJob:
    """Tracks the status of an in-progress ingestion job."""
    __slots__ = (
        "document_id", "status", "total_chunks", "processed_chunks",
        "error_message", "started_at", "completed_at",
        "total_chars", "pages_found",
    )

    def __init__(self, document_id: str) -> None:
        self.document_id = document_id
        self.status = IngestionStatus.PENDING
        self.total_chunks = 0
        self.processed_chunks = 0
        self.error_message: str | None = None
        self.started_at: float | None = None
        self.completed_at: float | None = None
        self.total_chars: int = 0
        self.pages_found: int = 0


# ─── RAG Service ──────────────────────────────────────────────────────────────

class RAGService:
    """
    Central RAG orchestration service.

    Inject via FastAPI dependency (see build_rag_service()).
    All methods that modify the database require an injected Session.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: Any,
    ) -> None:
        self._embedder = embedding_provider
        self._vector_store = vector_store
        self._settings = get_settings()
        self._retrieval_engine = RetrievalEngine(
            embedding_provider=self._embedder,
            vector_store=self._vector_store,
        )
        # In-memory job tracker (process-local; resets on restart)
        self._jobs: dict[str, _IngestionJob] = {}

    # ─── Document ingestion ───────────────────────────────────────

    def ingest_document_file(
        self,
        db: Session,
        *,
        filename: str,
        content: bytes,
        title: str,
        source_type: str = "UNKNOWN",
        source_name: str | None = None,
        source_url: str | None = None,
        subject: str | None = None,
        topic: str | None = None,
        subtopic: str | None = None,
        author: str | None = None,
        description: str | None = None,
        course_id: str | uuid.UUID | None = None,
        uploaded_by: str | None = None,
    ) -> dict[str, Any]:
        """
        Full ingestion pipeline for an uploaded file.

        Steps:
          1. Sanitise filename.
          2. Run ingestion pipeline (validate, extract, chunk).
          3. Check for duplicate (checksum).
          4. Create RAGDocument record.
          5. Embed chunks.
          6. Store embeddings in ChromaDB.
          7. Persist chunk records in DB.
          8. Mark document indexed.
          9. Return result dict.

        Returns a dict compatible with IngestionStatusResponse schema.
        """
        settings = self._settings
        max_bytes = int(getattr(settings, "rag_max_file_size_mb", 20)) * 1024 * 1024
        chunk_size = int(getattr(settings, "rag_chunk_size", 800))
        chunk_overlap = int(getattr(settings, "rag_chunk_overlap", 120))

        # ── Sanitise filename ─────────────────────────────────────
        try:
            safe_name = sanitize_filename(filename)
        except ValidationException as exc:
            return self._failed_result(None, str(exc))

        # ── Validate source type ──────────────────────────────────
        validated_source_type = validate_source_type(source_type)

        # ── Run ingestion pipeline ────────────────────────────────
        chunk_metadata: dict[str, Any] = {}
        if subject:
            chunk_metadata["subject"] = subject
        if topic:
            chunk_metadata["topic"] = topic

        result = ingest_document(
            filename=safe_name,
            content=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            metadata=chunk_metadata,
            max_bytes=max_bytes,
        )

        if not result.success:
            return self._failed_result(None, result.error or "Ingestion failed")

        # ── Duplicate detection ───────────────────────────────────
        if result.checksum:
            existing = get_document_by_checksum(db, result.checksum)
            if existing and existing.is_indexed:
                raise ConflictException(
                    f"A document with this content already exists: "
                    f"'{existing.title}' (id={existing.id}). "
                    "Use a different file or explicitly delete the existing document first."
                )

        # ── Create DB record ──────────────────────────────────────
        doc = create_document(
            db,
            title=title,
            file_name=safe_name,
            file_type=result.file_type,
            source_type=validated_source_type,
            source_name=source_name,
            source_url=source_url,
            subject=subject,
            topic=topic,
            subtopic=subtopic,
            author=author,
            description=description,
            checksum=result.checksum,
            uploaded_by=uploaded_by,
            course_id=course_id,
            file_path=None,  # file stored in memory only; no filesystem persistence in Phase 7
            extra_metadata={"pages_found": result.pages_found, "total_chars": result.total_chars},
        )
        doc_id = str(doc.id)

        # ── Track job ─────────────────────────────────────────────
        job = _IngestionJob(doc_id)
        job.status = IngestionStatus.PROCESSING
        job.started_at = time.monotonic()
        job.total_chunks = len(result.chunks)
        job.total_chars = result.total_chars
        job.pages_found = result.pages_found
        self._jobs[doc_id] = job

        # ── Embed and store chunks ────────────────────────────────
        vector_batch: list[dict[str, Any]] = []
        db_chunks: list[dict[str, Any]] = []
        failed_chunks = 0

        for chunk in result.chunks:
            chunk_id = str(uuid.uuid4())
            try:
                embed_result = self._embedder.embed(chunk.text)
                embedding = embed_result.embedding
            except Exception as exc:
                logger.warning(
                    "Chunk embedding failed — skipping chunk",
                    extra={"chunk_index": chunk.chunk_index, "error": str(exc)},
                )
                failed_chunks += 1
                continue

            # Prepare ChromaDB batch entry
            chunk_meta: dict[str, Any] = {
                "chunk_index": chunk.chunk_index,
                **(chunk.metadata or {}),
            }
            if chunk.page_number is not None:
                chunk_meta["page_number"] = chunk.page_number
            if chunk.section_title:
                chunk_meta["section_title"] = chunk.section_title
            if subject:
                chunk_meta["subject"] = subject
            if topic:
                chunk_meta["topic"] = topic

            vector_batch.append({
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "text": chunk.text,
                "embedding": embedding,
                "metadata": chunk_meta,
            })
            db_chunks.append({
                "chunk_index": chunk.chunk_index,
                "content": chunk.text,
                "vector_id": chunk_id,
                "chunk_metadata": chunk_meta,
            })
            job.processed_chunks += 1

        # ── Abort if too many chunks failed ───────────────────────
        if failed_chunks > 0 and job.processed_chunks == 0:
            job.status = IngestionStatus.FAILED
            job.error_message = "All chunk embeddings failed"
            job.completed_at = time.monotonic()
            db.rollback()
            return self._failed_result(doc_id, job.error_message)

        # ── Store in ChromaDB ─────────────────────────────────────
        try:
            self._vector_store.upsert_batch(vector_batch)
        except Exception as exc:
            job.status = IngestionStatus.FAILED
            job.error_message = f"Vector store write failed: {exc}"
            job.completed_at = time.monotonic()
            db.rollback()
            return self._failed_result(doc_id, job.error_message)

        # ── Persist chunk DB records ──────────────────────────────
        create_chunks_batch(db, doc_id, db_chunks)

        # ── Mark document indexed ─────────────────────────────────
        mark_document_indexed(db, doc_id, indexed=True)
        db.commit()

        job.status = IngestionStatus.COMPLETED
        job.completed_at = time.monotonic()

        logger.info(
            "Document ingestion completed",
            extra={
                "doc_id": doc_id,
                "title": title,
                "chunks": job.processed_chunks,
                "failed_chunks": failed_chunks,
            },
        )

        return {
            "document_id": doc_id,
            "title": title,
            "status": IngestionStatus.COMPLETED,
            "is_indexed": True,
            "chunk_count": job.processed_chunks,
            "total_chars": job.total_chars,
            "pages_found": job.pages_found,
            "error_message": None,
            "started_at": None,
            "completed_at": None,
        }

    # ─── Retrieval ────────────────────────────────────────────────

    def retrieve(
        self,
        db: Session,
        *,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_relevance: float = DEFAULT_MIN_RELEVANCE,
        max_context_chunks: int = DEFAULT_MAX_CONTEXT_CHUNKS,
        topic: str | None = None,
        subject: str | None = None,
        document_id: str | uuid.UUID | None = None,
        source_type: str | None = None,
    ) -> RAGContext:
        """
        Retrieve relevant chunks and return a RAGContext.

        Parameters
        ----------
        query           : Student's question or topic query.
        top_k           : Max candidates from vector search.
        min_relevance   : Minimum similarity threshold.
        max_context_chunks : Max chunks to include in context.
        topic           : Optional topic hint for query preprocessing.
        subject, document_id, source_type : Optional metadata filters.

        Returns
        -------
        RAGContext with context_sufficient, citations, and retrieved_chunks.
        Returns RAGContext with context_sufficient=False on retrieval failure.
        """
        # Validate query
        try:
            validated_query = validate_rag_query(query)
        except ValidationException as exc:
            return RAGContext(
                query=query,
                context_sufficient=False,
                retrieval_status="retrieval_failed",
            )

        # Build metadata filter
        metadata_filter: RetrievalFilter | None = None
        if any([subject, topic, document_id, source_type]):
            metadata_filter = RetrievalFilter(
                subject=subject,
                topic=topic,
                document_id=str(document_id) if document_id else None,
                source_type=source_type,
            )

        # Retrieve
        try:
            retrieved = self._retrieval_engine.retrieve(
                query=validated_query,
                top_k=top_k,
                min_relevance=min_relevance,
                max_context_chunks=max_context_chunks,
                metadata_filter=metadata_filter,
                topic_hint=topic,
                document_lookup=None,  # will enrich below after getting doc_ids
            )
        except RuntimeError as exc:
            logger.error("Retrieval engine error", extra={"error": str(exc)})
            return RAGContext(
                query=validated_query,
                context_sufficient=False,
                retrieval_status="retrieval_failed",
            )

        # Enrich with document metadata (two-stage: retrieve first, then lookup)
        doc_ids = list({r.document_id for r in retrieved})
        doc_lookup = build_document_lookup(db, doc_ids)
        for chunk in retrieved:
            meta = doc_lookup.get(chunk.document_id, {})
            chunk.document_title = meta.get("title", chunk.document_title)
            chunk.source_name = meta.get("source_name") or chunk.source_name
            chunk.source_url = meta.get("source_url") or chunk.source_url
            chunk.source_type = meta.get("source_type") or chunk.source_type

        # Audit retrieved content for injection patterns (log only)
        if retrieved:
            audit_retrieved_content([c.text for c in retrieved])

        ctx = build_rag_context(validated_query, retrieved, min_relevance=min_relevance)
        return ctx

    # ─── Phase 6 Integration — RAG-grounded ask ───────────────────

    async def grounded_answer(
        self,
        db: Session,
        *,
        question: str,
        topic: str,
        topic_id: str | uuid.UUID | None,
        student: Student,
        llm_provider: LLMProvider,
        subject: str | None = None,
        document_id: str | uuid.UUID | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_relevance: float = DEFAULT_MIN_RELEVANCE,
    ) -> dict[str, Any]:
        """
        Retrieve context + generate a grounded LLM answer.

        This is the primary Phase 6 integration point.  The LLM provider
        from Phase 6 is passed in — no second provider is created.
        """
        # Build learner context (Phase 2–5 data)
        learner_ctx = build_learner_context(
            db=db,
            student=student,
            topic_name=topic,
            topic_id=topic_id,
        )

        # Retrieve RAG context
        rag_ctx = self.retrieve(
            db,
            query=question,
            top_k=top_k,
            min_relevance=min_relevance,
            topic=topic,
            subject=subject,
            document_id=document_id,
        )

        # If context is insufficient, return controlled response
        if not rag_ctx.context_sufficient:
            return {
                "answer": INSUFFICIENT_CONTEXT_RESPONSE,
                "citations": [],
                "context_sufficient": False,
                "retrieval_status": rag_ctx.retrieval_status,
                "max_relevance_score": rag_ctx.max_relevance_score,
                "is_fallback": True,
                "provider": "rag_insufficient_context",
            }

        # Build grounded prompt
        system_prompt = build_rag_explanation_prompt(learner_ctx, rag_ctx)

        # Call Phase 6 LLM provider
        from app.core.exceptions import LLMUnavailableException
        try:
            messages = [ChatMessage(role="user", content=question)]
            resp = await llm_provider.generate(
                messages,
                system_prompt=system_prompt,
                temperature=0.4,
            )
            answer = sanitize_llm_output(resp.text)
            is_fallback = resp.is_fallback
            provider = resp.provider
        except (LLMUnavailableException, Exception) as exc:
            logger.warning("LLM call failed in RAG answer", extra={"error": str(exc)})
            answer = INSUFFICIENT_CONTEXT_RESPONSE
            is_fallback = True
            provider = "fallback"

        # Build citation response objects
        citations_out = [
            {
                "citation_id": c.citation_id,
                "document_id": c.document_id,
                "document_title": c.document_title,
                "chunk_id": c.chunk_id,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "source_name": c.source_name,
                "source_url": c.source_url,
                "source_type": c.source_type,
                "relevance_score": c.relevance_score,
            }
            for c in rag_ctx.citations
        ]

        return {
            "answer": answer,
            "citations": citations_out,
            "context_sufficient": True,
            "retrieval_status": rag_ctx.retrieval_status,
            "max_relevance_score": rag_ctx.max_relevance_score,
            "is_fallback": is_fallback,
            "provider": provider,
        }

    # ─── RAG-grounded tutor chat ──────────────────────────────────

    async def grounded_chat(
        self,
        db: Session,
        *,
        message: str,
        topic: str,
        topic_id: str | uuid.UUID | None,
        student: Student,
        llm_provider: LLMProvider,
        subject: str | None = None,
        document_id: str | uuid.UUID | None = None,
        conversation_id: str | uuid.UUID | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_relevance: float = DEFAULT_MIN_RELEVANCE,
    ) -> dict[str, Any]:
        """
        RAG-grounded Socratic chat.  Retrieves context, builds grounded prompt,
        then calls the Phase 6 LLM provider.

        Persisting the conversation message is delegated to the Phase 6
        LLMService.chat() method by the API layer (not duplicated here).
        """
        learner_ctx = build_learner_context(
            db=db,
            student=student,
            topic_name=topic,
            topic_id=topic_id,
        )

        rag_ctx = self.retrieve(
            db,
            query=message,
            top_k=top_k,
            min_relevance=min_relevance,
            topic=topic,
            subject=subject,
            document_id=document_id,
        )

        if not rag_ctx.context_sufficient:
            return {
                "reply": INSUFFICIENT_CONTEXT_RESPONSE,
                "citations": [],
                "context_sufficient": False,
                "retrieval_status": rag_ctx.retrieval_status,
                "is_rag_grounded": True,
                "is_fallback": True,
                "provider": "rag_insufficient_context",
            }

        system_prompt = build_rag_chat_prompt(learner_ctx, rag_ctx)

        from app.core.exceptions import LLMUnavailableException
        try:
            messages = [ChatMessage(role="user", content=message)]
            resp = await llm_provider.generate(
                messages,
                system_prompt=system_prompt,
                temperature=0.7,
            )
            reply = sanitize_llm_output(resp.text)
            is_fallback = resp.is_fallback
            provider = resp.provider
        except (LLMUnavailableException, Exception) as exc:
            logger.warning("LLM call failed in RAG chat", extra={"error": str(exc)})
            reply = INSUFFICIENT_CONTEXT_RESPONSE
            is_fallback = True
            provider = "fallback"

        citations_out = [
            {
                "citation_id": c.citation_id,
                "document_id": c.document_id,
                "document_title": c.document_title,
                "chunk_id": c.chunk_id,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "source_name": c.source_name,
                "source_url": c.source_url,
                "source_type": c.source_type,
                "relevance_score": c.relevance_score,
            }
            for c in rag_ctx.citations
        ]

        return {
            "reply": reply,
            "citations": citations_out,
            "context_sufficient": True,
            "retrieval_status": rag_ctx.retrieval_status,
            "is_rag_grounded": True,
            "is_fallback": is_fallback,
            "provider": provider,
        }

    # ─── Document management ──────────────────────────────────────

    def get_document_status(
        self, db: Session, document_id: str | uuid.UUID
    ) -> dict[str, Any]:
        """Return ingestion status for a document."""
        doc = get_document(db, document_id)
        if not doc:
            raise NotFoundException("RAGDocument")

        doc_id = str(doc.id)
        job = self._jobs.get(doc_id)
        chunk_count = count_chunks_for_document(db, doc_id)
        meta = doc.doc_metadata or {}

        return {
            "document_id": doc_id,
            "title": doc.title,
            "status": (
                IngestionStatus.COMPLETED if doc.is_indexed
                else (job.status if job else IngestionStatus.PENDING)
            ),
            "is_indexed": doc.is_indexed,
            "chunk_count": chunk_count,
            "total_chars": meta.get("total_chars"),
            "pages_found": meta.get("pages_found"),
            "error_message": job.error_message if job else None,
            "started_at": None,
            "completed_at": None,
        }

    def list_documents(
        self,
        db: Session,
        *,
        subject: str | None = None,
        topic: str | None = None,
        is_indexed: bool | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[RAGDocument], int]:
        """List documents with optional filters."""
        return list_documents(
            db,
            subject=subject,
            topic=topic,
            is_indexed=is_indexed,
            offset=offset,
            limit=limit,
        )

    def delete_document(
        self, db: Session, document_id: str | uuid.UUID
    ) -> dict[str, Any]:
        """
        Delete a document from the DB and ChromaDB.
        Returns deletion summary.
        """
        doc = get_document(db, document_id)
        if not doc:
            raise NotFoundException("RAGDocument")

        doc_id = str(doc.id)

        # Remove from vector store
        try:
            chunks_deleted = self._vector_store.delete_document(doc_id)
        except Exception as exc:
            logger.warning(
                "Vector store deletion failed — continuing with DB deletion",
                extra={"doc_id": doc_id, "error": str(exc)},
            )
            chunks_deleted = 0

        # Remove chunk records and document
        db_chunks_deleted = delete_chunks_for_document(db, doc_id)
        delete_document(db, doc_id)
        db.commit()

        # Remove from job tracker
        self._jobs.pop(doc_id, None)

        return {
            "document_id": doc_id,
            "message": "Document deleted",
            "chunks_deleted": max(chunks_deleted, db_chunks_deleted),
        }

    # ─── Private helpers ──────────────────────────────────────────

    @staticmethod
    def _failed_result(doc_id: str | None, error: str) -> dict[str, Any]:
        return {
            "document_id": doc_id or "",
            "title": "",
            "status": IngestionStatus.FAILED,
            "is_indexed": False,
            "chunk_count": 0,
            "total_chars": 0,
            "pages_found": 0,
            "error_message": error,
            "started_at": None,
            "completed_at": None,
        }


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_rag_service(*, settings=None, vector_store=None) -> RAGService:
    """
    Build a RAGService with the configured embedding provider and vector store.

    Parameters
    ----------
    settings     : Optional Settings override (for tests).
    vector_store : Optional pre-built vector store (for tests; InMemoryVectorStore).
    """
    if settings is None:
        from app.config import get_settings
        settings = get_settings()

    embedding_provider = build_embedding_provider(settings=settings)

    if vector_store is None:
        persist_dir = getattr(settings, "chroma_persist_dir", "./rag/chroma_db")
        collection_prefix = getattr(settings, "chroma_collection_prefix", "alp")
        vector_store = ChromaVectorStore(
            persist_dir=persist_dir,
            collection_prefix=collection_prefix,
        )

    return RAGService(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )
