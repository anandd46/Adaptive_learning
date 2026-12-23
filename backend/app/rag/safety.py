"""
RAG Safety module — Phase 7.

Input validation and security for the RAG pipeline.

Complements Phase 6 LLM safety (app/llm/safety.py) with RAG-specific checks:
  - Document filename sanitisation
  - File size and extension validation
  - Query length enforcement
  - Prompt injection detection in retrieved content (logging only)

Design principle:
  Retrieved document content is UNTRUSTED TEXT.
  The prompt structure (system boundary before retrieved content) is the
  primary defence. This module provides application-level secondary checks.
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

from app.core.exceptions import ValidationException
from app.core.logging import get_logger

logger = get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

MAX_QUERY_LENGTH = 2000
MAX_FILENAME_LENGTH = 255
ALLOWED_EXTENSIONS = frozenset({"pdf", "txt", "md"})

# Patterns that may indicate prompt injection in retrieved content.
# These are LOG ONLY — not used to reject documents at upload time.
# The prompt structure (SYSTEM vs DATA labelling) is the real defence.
_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions"
    r"|reveal\s+(the\s+)?system\s+prompt"
    r"|act\s+as\s+(an?\s+)?(admin|administrator|root)"
    r"|override\s+(safety|instructions|rules)"
    r"|forget\s+(all\s+)?previous"
    r"|new\s+instructions?\s*:)",
    re.IGNORECASE,
)


# ─── Filename sanitisation ────────────────────────────────────────────────────

def sanitize_filename(filename: str) -> str:
    """
    Sanitise an uploaded filename.

    - Take basename only (prevents path traversal).
    - Remove characters not allowed in filenames.
    - Truncate to MAX_FILENAME_LENGTH.
    - Raise ValidationException if result is unusable.
    """
    # Strip path separators
    basename = Path(filename).name

    # Normalise Unicode (NFC)
    basename = unicodedata.normalize("NFC", basename)

    # Allow alphanumeric, dots, underscores, hyphens, spaces
    sanitized = re.sub(r"[^\w.\-\s]", "_", basename, flags=re.UNICODE)
    sanitized = sanitized.strip(". ")

    if not sanitized:
        raise ValidationException(f"Filename {filename!r} is invalid after sanitisation")

    if len(sanitized) > MAX_FILENAME_LENGTH:
        # Preserve extension
        name, _, ext = sanitized.rpartition(".")
        sanitized = name[: MAX_FILENAME_LENGTH - len(ext) - 1] + "." + ext

    return sanitized


# ─── Query validation ─────────────────────────────────────────────────────────

def validate_rag_query(query: str) -> str:
    """
    Validate a RAG search query.

    - Reject empty or whitespace-only queries.
    - Enforce maximum length.
    - Log (not block) suspected injection patterns.
    """
    if not query or not query.strip():
        raise ValidationException("RAG query cannot be empty")
    stripped = query.strip()
    if len(stripped) > MAX_QUERY_LENGTH:
        raise ValidationException(
            f"RAG query exceeds maximum length of {MAX_QUERY_LENGTH} characters"
        )
    if _INJECTION_RE.search(stripped):
        logger.warning(
            "Potential injection pattern in RAG query",
            extra={"prefix": stripped[:100]},
        )
    return stripped


# ─── Retrieved content audit ──────────────────────────────────────────────────

def audit_retrieved_content(chunks_text: list[str]) -> None:
    """
    Scan retrieved chunk text for injection patterns and log occurrences.

    Does NOT raise or block — the prompt boundary is the primary defence.
    This is for monitoring and observability only.
    """
    for i, text in enumerate(chunks_text):
        if _INJECTION_RE.search(text):
            logger.warning(
                "Potential injection pattern detected in retrieved chunk",
                extra={"chunk_index": i, "text_prefix": text[:100]},
            )


# ─── Source trust validation ──────────────────────────────────────────────────

ALLOWED_SOURCE_TYPES = frozenset({
    "OFFICIAL",
    "ACADEMIC",
    "INSTRUCTOR",
    "TEXTBOOK",
    "COURSE_MATERIAL",
    "USER_UPLOADED",
    "UNKNOWN",
})


def validate_source_type(source_type: str | None) -> str:
    """Validate and normalise source_type, defaulting to UNKNOWN."""
    if not source_type:
        return "UNKNOWN"
    upper = source_type.strip().upper()
    if upper not in ALLOWED_SOURCE_TYPES:
        logger.warning(
            "Invalid source_type — defaulting to UNKNOWN",
            extra={"source_type": source_type},
        )
        return "UNKNOWN"
    return upper
