"""
Document chunking — Phase 7 RAG Service.

Implements configurable token-aware text splitting with overlap.
Configuration parameters:
  RAG_CHUNK_SIZE    — target chunk size in characters (default: 800)
  RAG_CHUNK_OVERLAP — overlap between consecutive chunks (default: 120)

Design notes:
  - Chunking is character-based (not token-based) to avoid requiring tiktoken
    at chunk time.  Chunk sizes are approximate.
  - Section boundaries (Markdown headings, double newlines) are preferred as
    split points when they fall within the chunk window.
  - Short documents that are smaller than chunk_size are returned as-is.
  - Empty documents return an empty list — the ingestion pipeline treats this
    as a processing failure, not a success.

These parameters are engineering defaults, NOT empirically validated values.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# ─── Value Objects ────────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    """A single text chunk ready for embedding."""
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_number: int | None = None
    section_title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text or not self.text.strip()


# ─── Boundary detection ───────────────────────────────────────────────────────

# Patterns that make good chunk boundaries (prefer splitting here)
_BOUNDARY_PATTERNS = re.compile(
    r"\n#{1,6}\s+[^\n]+\n"   # Markdown headings
    r"|\n\n"                  # Double newlines
    r"|\n---+\n"              # Horizontal rules
    r"|\n===+\n",
)


def _find_best_split_point(text: str, target: int, window: int = 80) -> int:
    """
    Find the best character position to split text near `target`.

    Prefers a boundary pattern within [target - window, target + window].
    Falls back to nearest whitespace, then hard-cuts at `target`.
    """
    lo = max(0, target - window)
    hi = min(len(text), target + window)
    segment = text[lo:hi]

    # Look for preferred boundaries
    best_pos = None
    for m in _BOUNDARY_PATTERNS.finditer(segment):
        pos = lo + m.start()
        if best_pos is None or abs(pos - target) < abs(best_pos - target):
            best_pos = pos
    if best_pos is not None:
        return best_pos

    # Fall back to nearest whitespace
    for i in range(target, max(lo - 1, -1), -1):
        if i < len(text) and text[i].isspace():
            return i
    return target


# ─── Main chunker ─────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    page_number: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """
    Split `text` into overlapping chunks.

    Parameters
    ----------
    text          : Cleaned document text to split.
    chunk_size    : Target chunk size in characters.
    chunk_overlap : Number of characters to repeat at chunk boundaries.
    page_number   : Source page number (forwarded to every chunk if single page).
    metadata      : Additional metadata forwarded to every chunk.

    Returns
    -------
    List of TextChunk objects.  Empty list if text is empty/whitespace-only.

    Notes
    -----
    - chunk_size must be > chunk_overlap; otherwise overlap defaults to
      chunk_size // 6.
    - Minimum chunk size is 50 characters (shorter chunks discarded).
    """
    meta = metadata or {}
    text = text.strip()

    if not text:
        return []

    if chunk_overlap >= chunk_size:
        chunk_overlap = chunk_size // 6

    chunks: list[TextChunk] = []
    start = 0
    idx = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # If we're not at the final chunk, find a better split point
        if end < len(text):
            end = _find_best_split_point(text, end)

        chunk_text_val = text[start:end].strip()

        # Skip trivially short chunks (likely artifacts)
        if len(chunk_text_val) >= 50:
            # Try to extract a section title from the chunk start
            section_title = _extract_section_title(chunk_text_val)
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    text=chunk_text_val,
                    char_start=start,
                    char_end=end,
                    page_number=page_number,
                    section_title=section_title,
                    metadata=dict(meta),
                )
            )
            idx += 1

        # Advance with overlap
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = start + max(1, chunk_size - chunk_overlap)
        start = next_start

    return chunks


def chunk_text_by_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """
    Chunk a list of (page_number, text) tuples, preserving page metadata.

    Chunks do not cross page boundaries — each page is chunked independently.
    """
    all_chunks: list[TextChunk] = []
    global_idx = 0
    for page_num, page_text in pages:
        page_chunks = chunk_text(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_number=page_num,
            metadata=metadata,
        )
        for c in page_chunks:
            c.chunk_index = global_idx
            global_idx += 1
            all_chunks.append(c)
    return all_chunks


# ─── Helpers ──────────────────────────────────────────────────────────────────

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_PLAIN_CAPS_RE = re.compile(r"^([A-Z][A-Za-z\s]{3,60})$", re.MULTILINE)


def _extract_section_title(text: str) -> str | None:
    """Extract a heading from the start of a chunk if present."""
    # Check Markdown headings
    m = _HEADING_RE.search(text[:200])
    if m:
        return m.group(1).strip()
    # Check ALL-CAPS or Title-Case lines at the very start
    first_line = text.split("\n")[0].strip()
    if first_line and len(first_line) < 80 and (
        first_line.isupper() or _PLAIN_CAPS_RE.match(first_line)
    ):
        return first_line
    return None
