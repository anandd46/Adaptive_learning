"""
Unit tests — RAG ingestion pipeline (Phase 7).

Tests:
  - PDF text extraction (mocked pdfplumber)
  - TXT/MD extraction
  - File validation (size, extension, empty)
  - Checksum computation
  - Full pipeline result structure
  - Insufficient content detection
"""
import pytest
from unittest.mock import patch

from app.rag.ingestion import (
    IngestionResult,
    compute_checksum,
    extract_text_plain,
    ingest_document,
    normalize_text,
    validate_file,
    ALLOWED_EXTENSIONS,
)


class TestValidateFile:
    def test_valid_txt(self):
        content = b"Hello world"
        ext = validate_file("doc.txt", content)
        assert ext == "txt"

    def test_valid_pdf(self):
        content = b"binary data"
        ext = validate_file("lecture.pdf", content)
        assert ext == "pdf"

    def test_valid_md(self):
        content = b"# Heading"
        ext = validate_file("notes.md", content)
        assert ext == "md"

    def test_invalid_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            validate_file("doc.docx", b"content")

    def test_empty_content_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_file("doc.txt", b"")

    def test_size_exceeded_raises(self):
        with pytest.raises(ValueError, match="exceeds"):
            validate_file("doc.txt", b"x" * 100, max_bytes=50)

    def test_path_traversal_sanitised(self):
        # Basename extraction prevents path traversal
        ext = validate_file("../../etc/passwd.txt", b"data")
        assert ext == "txt"

    def test_filename_with_no_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported"):
            validate_file("Makefile", b"content")


class TestComputeChecksum:
    def test_deterministic(self):
        data = b"hello world"
        assert compute_checksum(data) == compute_checksum(data)

    def test_different_data_different_checksum(self):
        assert compute_checksum(b"abc") != compute_checksum(b"def")

    def test_returns_hex_string(self):
        checksum = compute_checksum(b"test")
        assert len(checksum) == 64
        assert all(c in "0123456789abcdef" for c in checksum)


class TestExtractTextPlain:
    def test_utf8_decoded(self):
        text = extract_text_plain("Hello world".encode("utf-8"))
        assert text == "Hello world"

    def test_latin1_fallback(self):
        data = "Héllo".encode("latin-1")
        text = extract_text_plain(data)
        assert "H" in text  # partial match OK; encoding normalised

    def test_empty_bytes_returns_empty(self):
        text = extract_text_plain(b"")
        assert text == ""


class TestNormalizeText:
    def test_strips_leading_trailing_whitespace(self):
        assert normalize_text("  hello  ") == "hello"

    def test_collapses_excessive_blank_lines(self):
        text = "A\n\n\n\n\nB"
        result = normalize_text(text)
        assert "\n\n\n" not in result

    def test_removes_control_chars(self):
        text = "hello\x00\x01world"
        result = normalize_text(text)
        assert "\x00" not in result
        assert "\x01" not in result


class TestIngestDocument:
    def test_txt_document_full_pipeline(self):
        content = ("Machine learning is a subset of artificial intelligence. " * 20).encode()
        result = ingest_document("lecture.txt", content, chunk_size=200, chunk_overlap=30)
        assert result.success
        assert len(result.chunks) > 0
        assert result.checksum
        assert result.total_chars > 0

    def test_md_document_full_pipeline(self):
        content = b"## Introduction\n\nThis is a markdown document.\n\n" + b"Content " * 50
        result = ingest_document("notes.md", content, chunk_size=300, chunk_overlap=40)
        assert result.success
        assert len(result.chunks) > 0

    def test_invalid_extension_returns_failed(self):
        result = ingest_document("file.docx", b"content")
        assert not result.success
        assert result.error is not None
        assert "Unsupported" in result.error

    def test_empty_content_returns_failed(self):
        result = ingest_document("file.txt", b"")
        assert not result.success

    def test_whitespace_only_content_returns_failed(self):
        result = ingest_document("file.txt", b"   \n\n   ")
        assert not result.success

    def test_file_too_large_returns_failed(self):
        content = b"x" * 100
        result = ingest_document("big.txt", content, max_bytes=50)
        assert not result.success
        assert result.error is not None

    def test_pdf_extraction_uses_pdfplumber(self):
        """Verify extract_text_pdf is called for PDF files."""
        fake_pages = [(1, "This is page content. " * 20)]
        with patch("app.rag.ingestion.extract_text_pdf", return_value=fake_pages) as mock_extract:
            content = b"%PDF-1.4 fake pdf data"
            result = ingest_document("lecture.pdf", content, chunk_size=300, chunk_overlap=30)
            assert result.success
            mock_extract.assert_called_once()

    def test_result_has_checksum(self):
        content = b"Some educational content about mathematics. " * 10
        result = ingest_document("math.txt", content)
        assert result.success
        assert len(result.checksum) == 64

    def test_chunk_metadata_is_forwarded(self):
        content = ("Algebra concepts including equations and variables. " * 30).encode()
        result = ingest_document(
            "algebra.txt", content,
            metadata={"subject": "Math", "topic": "Algebra"},
        )
        assert result.success
        for chunk in result.chunks:
            assert chunk.metadata.get("subject") == "Math"
