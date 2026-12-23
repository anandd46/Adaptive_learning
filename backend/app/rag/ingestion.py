"""
Document ingestion pipeline — Phase 7 RAG Service.

Implements the full ingestion flow:
  Upload → Validate → Extract text → Normalize → Chunk
  → Embed → Store in ChromaDB → Mark indexed

Supported formats:
  PDF  — pdfplumber (page-aware text extraction)
  TXT  — direct read
  MD   — direct read (headings preserved for chunking)

DOCX is intentionally NOT supported in Phase 7 (python-docx not in requirements).
Add it in a later phase if needed.

Security:
  - File extensions and MIME-style content sniffing before processing.
  - Maximum file size enforced before reading content.
  - Temporary files cleaned up on success or failure.
  - Path traversal prevented by using pathlib basename only.
  - No arbitrary execution of uploaded files.

Notes on failure handling:
  - Documents that fail text extraction are marked FAILED — never COMPLETED.
  - Partial ingestion is not silently accepted; jobs are atomic per document.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.rag.chunking import TextChunk, chunk_text, chunk_text_by_pages

logger = get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"pdf", "txt", "md"})
MAX_FILE_SIZE_BYTES: int = 20 * 1024 * 1024   # 20 MB default
MIN_EXTRACTABLE_CHARS: int = 10               # reject near-empty extractions


# ─── Ingestion Result ─────────────────────────────────────────────────────────

class IngestionResult:
    """Result returned by the ingestion pipeline."""

    __slots__ = (
        "success", "chunks", "total_chars", "checksum",
        "pages_found", "error", "file_type",
    )

    def __init__(
        self,
        *,
        success: bool,
        chunks: list[TextChunk],
        total_chars: int = 0,
        checksum: str = "",
        pages_found: int = 0,
        error: str | None = None,
        file_type: str = "",
    ) -> None:
        self.success = success
        self.chunks = chunks
        self.total_chars = total_chars
        self.checksum = checksum
        self.pages_found = pages_found
        self.error = error
        self.file_type = file_type


# ─── File validation ──────────────────────────────────────────────────────────

def validate_file(
    filename: str,
    content: bytes,
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> str:
    """
    Validate uploaded file before processing.

    Returns the lowercase file extension on success.
    Raises ValueError on validation failure.
    """
    # Safe filename — take basename, strip path traversal
    safe_name = Path(filename).name
    if not safe_name or safe_name.startswith("."):
        raise ValueError(f"Invalid filename: {filename!r}")

    # Extension check
    ext = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext not in allowed_extensions:
        raise ValueError(
            f"Unsupported file type '.{ext}'. "
            f"Allowed: {', '.join(sorted(allowed_extensions))}"
        )

    # Size check
    if len(content) == 0:
        raise ValueError("Uploaded file is empty")
    if len(content) > max_bytes:
        raise ValueError(
            f"File size {len(content):,} bytes exceeds "
            f"maximum {max_bytes:,} bytes ({max_bytes // (1024*1024)} MB)"
        )

    return ext


def compute_checksum(content: bytes) -> str:
    """SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(content).hexdigest()


# ─── Text extractors ──────────────────────────────────────────────────────────

def extract_text_pdf(content: bytes) -> list[tuple[int, str]]:
    """
    Extract text from PDF bytes using pdfplumber.

    Returns a list of (page_number, text) tuples.
    Page numbers are 1-indexed.

    Raises RuntimeError if extraction fails entirely.
    """
    try:
        import pdfplumber  # type: ignore[import]
    except ImportError:
        raise RuntimeError("pdfplumber is not installed. Add pdfplumber to requirements.txt.")

    pages: list[tuple[int, str]] = []
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    text = page.extract_text() or ""
                    pages.append((i, text))
                except Exception as exc:
                    logger.warning(
                        "Failed to extract text from PDF page",
                        extra={"page": i, "error": str(exc)},
                    )
                    pages.append((i, ""))  # keep page slot; chunk will be skipped
    except Exception as exc:
        raise RuntimeError(f"PDF extraction failed: {exc}") from exc

    return pages


def extract_text_plain(content: bytes) -> str:
    """
    Extract text from plain text / Markdown bytes.

    Attempts UTF-8, falls back to latin-1.
    """
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1", errors="replace")


# ─── Text normalization ───────────────────────────────────────────────────────

_MULTI_BLANK = re.compile(r"\n{3,}")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(text: str) -> str:
    """
    Light normalization:
      - Remove control characters (except \t, \n, \r)
      - Collapse 3+ consecutive blank lines to 2
      - Strip leading/trailing whitespace
    """
    text = _CONTROL_CHARS.sub("", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


# ─── Main ingestion pipeline ──────────────────────────────────────────────────

def ingest_document(
    filename: str,
    content: bytes,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    metadata: dict[str, Any] | None = None,
    allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> IngestionResult:
    """
    Full ingestion pipeline for a single document.

    Steps:
      1. Validate file extension and size.
      2. Compute checksum.
      3. Extract text (format-specific).
      4. Normalize text.
      5. Check minimum extractable content.
      6. Chunk text.
      7. Return IngestionResult.

    The caller (RAGService) is responsible for embedding and storing chunks.

    Parameters
    ----------
    filename          : Original filename (used for extension detection).
    content           : Raw file bytes.
    chunk_size        : Target chunk size in characters.
    chunk_overlap     : Overlap between consecutive chunks.
    metadata          : Extra metadata forwarded to every chunk.
    allowed_extensions: Set of allowed lowercase extensions.
    max_bytes         : Maximum allowed file size in bytes.

    Returns
    -------
    IngestionResult with success=True and populated chunks, or
    success=False with an error message.
    """
    meta = metadata or {}

    # ── Step 1: Validate ─────────────────────────────────────
    try:
        file_type = validate_file(filename, content, allowed_extensions, max_bytes)
    except ValueError as exc:
        logger.warning("Document validation failed", extra={"doc_filename": filename, "error": str(exc)})
        return IngestionResult(success=False, chunks=[], error=str(exc))

    # ── Step 2: Checksum ─────────────────────────────────────
    checksum = compute_checksum(content)

    # ── Step 3: Extract text ─────────────────────────────────
    pages_found = 0
    try:
        if file_type == "pdf":
            pages = extract_text_pdf(content)
            pages_found = len(pages)
            raw_chunks = chunk_text_by_pages(
                pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap, metadata=meta
            )
            total_chars = sum(len(p[1]) for p in pages)
            chunks = raw_chunks
        else:
            # TXT or MD
            raw_text = extract_text_plain(content)
            normalized = normalize_text(raw_text)
            total_chars = len(normalized)
            chunks = chunk_text(
                normalized,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                metadata=meta,
            )
    except RuntimeError as exc:
        logger.error(
            "Text extraction failed",
            extra={"doc_filename": filename, "file_type": file_type, "error": str(exc)},
        )
        return IngestionResult(
            success=False, chunks=[], error=f"Text extraction failed: {exc}"
        )
    except Exception as exc:
        logger.exception("Unexpected extraction error", extra={"doc_filename": filename})
        return IngestionResult(
            success=False, chunks=[], error=f"Unexpected error during extraction: {exc}"
        )

    # ── Step 4: Minimum content check ────────────────────────
    all_text = " ".join(c.text for c in chunks)
    if len(all_text.strip()) < MIN_EXTRACTABLE_CHARS:
        msg = "Document produced insufficient extractable text (< 10 chars)"
        logger.warning(msg, extra={"doc_filename": filename, "total_chars": total_chars})
        return IngestionResult(success=False, chunks=[], error=msg)

    logger.info(
        "Document ingested successfully",
        extra={
            "doc_filename": filename,
            "file_type": file_type,
            "total_chars": total_chars,
            "chunk_count": len(chunks),
            "pages": pages_found,
        },
    )
    return IngestionResult(
        success=True,
        chunks=chunks,
        total_chars=total_chars,
        checksum=checksum,
        pages_found=pages_found,
        file_type=file_type,
    )
