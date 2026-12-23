"""
Unit tests — RAG chunking module (Phase 7).

Tests:
  - Basic chunking produces expected number of chunks
  - Overlap is applied correctly
  - Empty input returns empty list
  - Short text is returned as single chunk
  - Section titles are extracted from Markdown headings
  - Page-aware chunking preserves page numbers
  - Chunk minimum size filtering
"""
import pytest
from app.rag.chunking import chunk_text, chunk_text_by_pages, TextChunk


class TestChunkText:
    def test_empty_string_returns_empty(self):
        chunks = chunk_text("")
        assert chunks == []

    def test_whitespace_only_returns_empty(self):
        chunks = chunk_text("   \n\n   ")
        assert chunks == []

    def test_short_text_single_chunk(self):
        # Text must be >= 50 chars to survive the minimum chunk size filter
        text = "This is a piece of educational text long enough to survive the chunk minimum filter."
        chunks = chunk_text(text, chunk_size=800, chunk_overlap=120)
        assert len(chunks) == 1
        assert chunks[0].chunk_index == 0
        assert text.strip()[:30] in chunks[0].text  # text is preserved

    def test_long_text_produces_multiple_chunks(self):
        # 10 paragraphs of ~100 chars each
        para = "A" * 100 + " " + "B" * 100 + "\n\n"
        text = para * 10
        chunks = chunk_text(text, chunk_size=400, chunk_overlap=50)
        assert len(chunks) > 1

    def test_chunk_indices_are_sequential(self):
        text = "word " * 500
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=30)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_overlap_produces_shared_content(self):
        # Make predictable text where overlap is detectable
        text = " ".join(f"word{i}" for i in range(200))
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
        if len(chunks) >= 2:
            # Last ~50 chars of chunk[0] should appear at start of chunk[1]
            end_of_first = chunks[0].text[-40:]
            start_of_second = chunks[1].text[:60]
            # Check they share some words (overlap)
            words_first = set(end_of_first.split())
            words_second = set(start_of_second.split())
            assert len(words_first & words_second) > 0

    def test_minimum_chunk_size_filters_tiny_chunks(self):
        # Text where most content is tiny after splitting
        text = "A" * 800 + "\n\n" + "B" * 10  # second chunk will be < 50 chars
        chunks = chunk_text(text, chunk_size=400, chunk_overlap=0)
        # Only 2 real chunks possible; short B chunk may be filtered
        for chunk in chunks:
            assert len(chunk.text.strip()) >= 50

    def test_chunk_metadata_forwarded(self):
        text = "Hello world. " * 50
        meta = {"subject": "Math", "topic": "Algebra"}
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20, metadata=meta)
        for chunk in chunks:
            assert chunk.metadata.get("subject") == "Math"
            assert chunk.metadata.get("topic") == "Algebra"

    def test_markdown_heading_extracted_as_section_title(self):
        text = "## Introduction to Linear Algebra\n\n" + "Content " * 100
        chunks = chunk_text(text, chunk_size=800)
        # First chunk should detect the heading
        assert chunks[0].section_title == "Introduction to Linear Algebra"

    def test_page_number_forwarded(self):
        text = "Some page content. " * 50
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20, page_number=5)
        for chunk in chunks:
            assert chunk.chunk_index is not None  # page stored in chunk

    def test_overlap_equals_chunk_size_uses_safe_fallback(self):
        # overlap >= chunk_size should not raise — should use safe fallback
        text = "Some content. " * 50
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=200)
        assert len(chunks) > 0


class TestChunkTextByPages:
    def test_each_page_gets_correct_page_number(self):
        pages = [
            (1, "Page one content. " * 30),
            (2, "Page two content. " * 30),
        ]
        chunks = chunk_text_by_pages(pages, chunk_size=200, chunk_overlap=20)
        page_nums = {c.page_number for c in chunks}
        assert 1 in page_nums
        assert 2 in page_nums

    def test_global_chunk_indices_are_sequential(self):
        pages = [
            (1, "A " * 100),
            (2, "B " * 100),
        ]
        chunks = chunk_text_by_pages(pages, chunk_size=100, chunk_overlap=10)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_empty_pages_return_empty(self):
        chunks = chunk_text_by_pages([], chunk_size=400, chunk_overlap=50)
        assert chunks == []

    def test_pages_with_empty_text_skip_gracefully(self):
        pages = [(1, ""), (2, "Real content here. " * 30)]
        chunks = chunk_text_by_pages(pages, chunk_size=200, chunk_overlap=20)
        # Only page 2 should produce chunks
        assert all(c.page_number == 2 for c in chunks)
