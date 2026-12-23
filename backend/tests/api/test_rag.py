"""
API tests — RAG Service endpoints (Phase 7).

Tests all RAG endpoints using FastAPI TestClient with in-memory DB and
MockEmbeddingProvider + InMemoryVectorStore.

Endpoints covered:
  POST   /api/v1/rag/documents         — upload document
  GET    /api/v1/rag/documents         — list documents
  GET    /api/v1/rag/documents/{id}    — get status
  DELETE /api/v1/rag/documents/{id}    — delete
  POST   /api/v1/rag/search            — semantic search
  POST   /api/v1/rag/ask               — RAG-grounded answer
  POST   /api/v1/rag/chat              — RAG-grounded chat

Authentication:
  - All endpoints use JWT tokens from registered test users.
  - Upload/Delete requires teacher role.
  - Search/Ask/Chat requires any authenticated user.

Dependencies are overridden to inject:
  - MockEmbeddingProvider (no external API calls)
  - InMemoryVectorStore (no ChromaDB needed)
  - MockProvider (no LLM API calls)
"""
import io
import pytest

from fastapi.testclient import TestClient
from app.rag.service import build_rag_service, RAGService
from app.rag.embeddings import MockEmbeddingProvider
from app.rag.vector_store import InMemoryVectorStore
from app.api.v1.rag import get_rag_service, get_llm_provider
from app.llm.providers.mock import MockProvider
from app.main import app


# ─── Test fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def rag_service_override():
    """Build RAGService with mock providers for testing."""
    provider = MockEmbeddingProvider()
    store = InMemoryVectorStore()
    service = RAGService(
        embedding_provider=provider,
        vector_store=store,
    )
    return service


@pytest.fixture
def mock_llm_provider():
    return MockProvider(response_text="This is a grounded answer based on retrieved content. [1]")


@pytest.fixture
def rag_client(db_session, rag_service_override, mock_llm_provider):
    """Test client with RAG service and LLM provider overridden."""
    from app.core.database import get_db

    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    def override_rag_service():
        return rag_service_override

    def override_llm():
        return mock_llm_provider

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_rag_service] = override_rag_service
    app.dependency_overrides[get_llm_provider] = override_llm

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()


@pytest.fixture
def teacher_token(rag_client):
    resp = rag_client.post("/api/v1/auth/register", json={
        "email": "ragteacher@test.com",
        "password": "testpassword123",
        "full_name": "RAG Teacher",
        "role": "teacher",
    })
    assert resp.status_code == 201
    return resp.json()["data"]["access_token"]


@pytest.fixture
def student_token(rag_client):
    resp = rag_client.post("/api/v1/auth/register", json={
        "email": "ragstudent@test.com",
        "password": "testpassword123",
        "full_name": "RAG Student",
        "role": "student",
    })
    assert resp.status_code == 201
    return resp.json()["data"]["access_token"]


@pytest.fixture
def teacher_headers(teacher_token):
    return {"Authorization": f"Bearer {teacher_token}"}


@pytest.fixture
def student_headers(student_token):
    return {"Authorization": f"Bearer {student_token}"}


def _make_txt_upload(title: str = "Test Document", subject: str = "Math"):
    """Create multipart form data for document upload."""
    content = (
        "This is an educational document about machine learning. "
        "Supervised learning is a type of machine learning where the model "
        "learns from labeled training data. Gradient descent optimises the "
        "loss function iteratively. "
    ) * 20  # ensure enough content to produce chunks
    return {
        "file": ("test_doc.txt", io.BytesIO(content.encode()), "text/plain"),
    }, {
        "title": title,
        "subject": subject,
        "topic": "Machine Learning",
        "source_type": "TEXTBOOK",
    }


# ─── Document Upload Tests ────────────────────────────────────────────────────

class TestDocumentUpload:
    def test_upload_txt_succeeds(self, rag_client, teacher_headers):
        files, data = _make_txt_upload()
        resp = rag_client.post(
            "/api/v1/rag/documents",
            files=files,
            data=data,
            headers=teacher_headers,
        )
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "completed"
        assert body["is_indexed"] is True
        assert body["chunk_count"] > 0
        assert body["document_id"]

    def test_upload_md_succeeds(self, rag_client, teacher_headers):
        content = b"## Introduction\n\nThis is a markdown document about algebra.\n\n" + b"Content " * 100
        resp = rag_client.post(
            "/api/v1/rag/documents",
            files={"file": ("notes.md", io.BytesIO(content), "text/markdown")},
            data={"title": "Algebra Notes", "source_type": "COURSE_MATERIAL"},
            headers=teacher_headers,
        )
        assert resp.status_code == 202
        assert resp.json()["is_indexed"] is True

    def test_upload_requires_teacher_role(self, rag_client, student_headers):
        files, data = _make_txt_upload()
        resp = rag_client.post(
            "/api/v1/rag/documents",
            files=files,
            data=data,
            headers=student_headers,
        )
        assert resp.status_code == 403

    def test_upload_requires_auth(self, rag_client):
        files, data = _make_txt_upload()
        resp = rag_client.post("/api/v1/rag/documents", files=files, data=data)
        assert resp.status_code == 401

    def test_upload_invalid_extension_fails(self, rag_client, teacher_headers):
        resp = rag_client.post(
            "/api/v1/rag/documents",
            files={"file": ("doc.docx", io.BytesIO(b"word doc content"), "application/octet-stream")},
            data={"title": "Word Doc"},
            headers=teacher_headers,
        )
        assert resp.status_code in (400, 422)

    def test_upload_empty_file_fails(self, rag_client, teacher_headers):
        resp = rag_client.post(
            "/api/v1/rag/documents",
            files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
            data={"title": "Empty Doc"},
            headers=teacher_headers,
        )
        assert resp.status_code in (400, 422)


# ─── Document List / Get Tests ────────────────────────────────────────────────

class TestDocumentListing:
    def test_list_documents_empty(self, rag_client, student_headers):
        resp = rag_client.get("/api/v1/rag/documents", headers=student_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert "documents" in body
        assert "total" in body
        assert isinstance(body["documents"], list)

    def test_list_documents_after_upload(self, rag_client, teacher_headers, student_headers):
        # Upload a document
        files, data = _make_txt_upload(title="Listed Document")
        rag_client.post(
            "/api/v1/rag/documents", files=files, data=data, headers=teacher_headers
        )
        resp = rag_client.get("/api/v1/rag/documents", headers=student_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] >= 1

    def test_get_document_status(self, rag_client, teacher_headers, student_headers):
        files, data = _make_txt_upload(title="Status Test Doc")
        upload_resp = rag_client.post(
            "/api/v1/rag/documents", files=files, data=data, headers=teacher_headers
        )
        doc_id = upload_resp.json()["document_id"]

        resp = rag_client.get(f"/api/v1/rag/documents/{doc_id}", headers=student_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["document_id"] == doc_id
        assert body["is_indexed"] is True

    def test_get_nonexistent_document_returns_404(self, rag_client, student_headers):
        resp = rag_client.get(
            "/api/v1/rag/documents/00000000-0000-0000-0000-000000000000",
            headers=student_headers,
        )
        assert resp.status_code == 404


# ─── Document Delete Tests ────────────────────────────────────────────────────

class TestDocumentDelete:
    def test_delete_document_succeeds(self, rag_client, teacher_headers):
        files, data = _make_txt_upload(title="To Delete")
        upload_resp = rag_client.post(
            "/api/v1/rag/documents", files=files, data=data, headers=teacher_headers
        )
        doc_id = upload_resp.json()["document_id"]

        resp = rag_client.delete(f"/api/v1/rag/documents/{doc_id}", headers=teacher_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["document_id"] == doc_id

    def test_delete_requires_teacher(self, rag_client, teacher_headers, student_headers):
        files, data = _make_txt_upload()
        upload_resp = rag_client.post(
            "/api/v1/rag/documents", files=files, data=data, headers=teacher_headers
        )
        doc_id = upload_resp.json()["document_id"]

        resp = rag_client.delete(f"/api/v1/rag/documents/{doc_id}", headers=student_headers)
        assert resp.status_code == 403

    def test_delete_nonexistent_returns_404(self, rag_client, teacher_headers):
        resp = rag_client.delete(
            "/api/v1/rag/documents/00000000-0000-0000-0000-000000000000",
            headers=teacher_headers,
        )
        assert resp.status_code == 404


# ─── Semantic Search Tests ────────────────────────────────────────────────────

class TestSemanticSearch:
    def test_search_empty_store_returns_no_results(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/search",
            json={"query": "machine learning", "top_k": 5},
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_retrieved"] == 0
        assert body["context_sufficient"] is False
        assert body["retrieval_status"] == "no_results"

    def test_search_after_upload_returns_results(self, rag_client, teacher_headers, student_headers):
        # Upload document
        files, data = _make_txt_upload(title="ML Guide", subject="CS")
        rag_client.post(
            "/api/v1/rag/documents", files=files, data=data, headers=teacher_headers
        )
        # Search with very low threshold (mock embeddings are hash-based)
        resp = rag_client.post(
            "/api/v1/rag/search",
            json={"query": "machine learning", "top_k": 5, "min_relevance": 0.0},
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body["chunks"], list)
        assert isinstance(body["citations"], list)

    def test_search_requires_auth(self, rag_client):
        resp = rag_client.post(
            "/api/v1/rag/search",
            json={"query": "machine learning"},
        )
        assert resp.status_code == 401

    def test_search_empty_query_fails(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/search",
            json={"query": ""},
            headers=student_headers,
        )
        assert resp.status_code == 422

    def test_search_response_schema(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/search",
            json={"query": "algebra", "top_k": 3},
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        required_keys = {
            "query", "chunks", "citations",
            "context_sufficient", "retrieval_status",
            "max_relevance_score", "total_retrieved",
        }
        assert required_keys.issubset(body.keys())


# ─── RAG Ask Tests ────────────────────────────────────────────────────────────

class TestRagAsk:
    def test_ask_no_context_returns_insufficient(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/ask",
            json={
                "question": "What is gradient descent?",
                "topic": "Machine Learning",
                "min_relevance": 0.70,
            },
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        # Empty store → no context
        assert body["context_sufficient"] is False
        assert body["is_fallback"] is True
        assert body["answer"]  # must not be empty even when insufficient

    def test_ask_with_context_returns_grounded_answer(
        self, rag_client, teacher_headers, student_headers
    ):
        # Upload document
        files, data = _make_txt_upload(title="ML Textbook")
        rag_client.post(
            "/api/v1/rag/documents", files=files, data=data, headers=teacher_headers
        )
        resp = rag_client.post(
            "/api/v1/rag/ask",
            json={
                "question": "What is supervised learning?",
                "topic": "Machine Learning",
                "min_relevance": 0.0,  # use 0.0 so mock embeddings pass threshold
            },
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"]
        assert isinstance(body["citations"], list)

    def test_ask_requires_auth(self, rag_client):
        resp = rag_client.post(
            "/api/v1/rag/ask",
            json={"question": "test", "topic": "Math"},
        )
        assert resp.status_code == 401

    def test_ask_response_schema(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/ask",
            json={"question": "Explain algebra", "topic": "Mathematics"},
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        required = {"answer", "citations", "context_sufficient", "retrieval_status",
                    "max_relevance_score", "is_fallback", "provider"}
        assert required.issubset(body.keys())

    def test_ask_empty_question_fails(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/ask",
            json={"question": "", "topic": "Math"},
            headers=student_headers,
        )
        assert resp.status_code == 422


# ─── RAG Chat Tests ───────────────────────────────────────────────────────────

class TestRagChat:
    def test_chat_no_rag_flag_returns_non_rag_response(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/chat",
            json={
                "message": "Explain gradient descent",
                "topic": "Machine Learning",
                "use_rag": False,
            },
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_rag_grounded"] is False
        assert body["reply"]

    def test_chat_with_rag_flag_triggers_retrieval(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/chat",
            json={
                "message": "What is supervised learning?",
                "topic": "Machine Learning",
                "use_rag": True,
            },
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_rag_grounded"] is True
        assert body["reply"]
        assert body["retrieval_status"] in (
            "no_results", "sufficient", "insufficient_context", "retrieval_failed"
        )

    def test_chat_requires_student_profile(self, rag_client, teacher_headers):
        # Teachers don't have student profiles — should fail validation
        resp = rag_client.post(
            "/api/v1/rag/chat",
            json={
                "message": "Explain ML",
                "topic": "ML",
                "use_rag": True,
            },
            headers=teacher_headers,
        )
        # Expect validation error since teacher has no student profile
        assert resp.status_code in (400, 422)

    def test_chat_response_schema(self, rag_client, student_headers):
        resp = rag_client.post(
            "/api/v1/rag/chat",
            json={"message": "What is algebra?", "topic": "Math", "use_rag": False},
            headers=student_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        required = {
            "conversation_id", "reply", "citations",
            "context_sufficient", "retrieval_status",
            "is_rag_grounded", "is_fallback", "provider",
        }
        assert required.issubset(body.keys())

    def test_chat_requires_auth(self, rag_client):
        resp = rag_client.post(
            "/api/v1/rag/chat",
            json={"message": "test", "topic": "Math", "use_rag": False},
        )
        assert resp.status_code == 401
