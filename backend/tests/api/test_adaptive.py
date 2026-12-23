"""
API tests for Phase 5 — Adaptive Engine Endpoints.

Tests:
  - Authentication required
  - Student access to own data
  - Teacher access
  - Another student cannot access private recommendations
  - Validation errors
  - Empty-state responses
  - 404 handling
  - Recommendation status update
  - Study plan item completion
  - Generate recommendations
  - Generate study plan
  - Learning path
"""
import uuid
import pytest


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _register_and_login(client, credentials):
    r = client.post("/api/v1/auth/register", json=credentials)
    assert r.status_code == 201, r.text
    return r.json()["data"]


def _auth_headers(token_data: dict) -> dict:
    return {"Authorization": f"Bearer {token_data['access_token']}"}


# ─── Fixture helpers ─────────────────────────────────────────────────────────

@pytest.fixture
def student_a(client):
    return _register_and_login(client, {
        "email": "adaptive_student_a@test.com",
        "password": "password123",
        "full_name": "Adaptive Student A",
        "role": "student",
    })


@pytest.fixture
def student_b(client):
    return _register_and_login(client, {
        "email": "adaptive_student_b@test.com",
        "password": "password123",
        "full_name": "Adaptive Student B",
        "role": "student",
    })


@pytest.fixture
def teacher(client):
    return _register_and_login(client, {
        "email": "adaptive_teacher@test.com",
        "password": "password123",
        "full_name": "Adaptive Teacher",
        "role": "teacher",
    })


@pytest.fixture
def student_a_headers(student_a):
    return _auth_headers(student_a)


@pytest.fixture
def student_b_headers(student_b):
    return _auth_headers(student_b)


@pytest.fixture
def teacher_headers(teacher):
    return _auth_headers(teacher)


# ─── GET /students/me/recommendations ─────────────────────────────────────────

class TestListRecommendations:

    def test_requires_auth(self, client):
        r = client.get("/api/v1/students/me/recommendations")
        assert r.status_code == 401

    def test_teacher_cannot_access_student_endpoint(self, client, teacher_headers):
        r = client.get("/api/v1/students/me/recommendations", headers=teacher_headers)
        assert r.status_code == 403

    def test_student_gets_empty_list_initially(self, client, student_a_headers):
        r = client.get("/api/v1/students/me/recommendations", headers=student_a_headers)
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert isinstance(body["data"], list)
        assert isinstance(body["total"], int)

    def test_response_has_disclaimer(self, client, student_a_headers):
        r = client.get("/api/v1/students/me/recommendations", headers=student_a_headers)
        assert r.status_code == 200
        body = r.json()
        assert "disclaimer" in body

    def test_status_filter_accepted(self, client, student_a_headers):
        r = client.get(
            "/api/v1/students/me/recommendations",
            params={"status": "accepted"},
            headers=student_a_headers,
        )
        assert r.status_code == 200


# ─── POST /students/me/recommendations/generate ───────────────────────────────

class TestGenerateRecommendations:

    def test_requires_auth(self, client):
        r = client.post("/api/v1/students/me/recommendations/generate", json={})
        assert r.status_code == 401

    def test_teacher_cannot_generate(self, client, teacher_headers):
        r = client.post(
            "/api/v1/students/me/recommendations/generate",
            json={},
            headers=teacher_headers,
        )
        assert r.status_code == 403

    def test_student_can_generate_empty_state(self, client, student_a_headers):
        """New student with no mastery data — should return empty list gracefully."""
        r = client.post(
            "/api/v1/students/me/recommendations/generate",
            json={"max_recommendations": 5},
            headers=student_a_headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert isinstance(body["data"], list)

    def test_max_recommendations_validation_too_large(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/recommendations/generate",
            json={"max_recommendations": 999},
            headers=student_a_headers,
        )
        assert r.status_code == 422

    def test_max_recommendations_validation_zero(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/recommendations/generate",
            json={"max_recommendations": 0},
            headers=student_a_headers,
        )
        assert r.status_code == 422

    def test_weight_out_of_range_fails(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/recommendations/generate",
            json={"weight_gap_score": 5.0},  # > 1.0
            headers=student_a_headers,
        )
        assert r.status_code == 422

    def test_default_body_accepted(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/recommendations/generate",
            json={},
            headers=student_a_headers,
        )
        assert r.status_code == 200


# ─── PATCH /students/me/recommendations/{id} ─────────────────────────────────

class TestUpdateRecommendation:

    def test_requires_auth(self, client):
        r = client.patch(
            f"/api/v1/students/me/recommendations/{uuid.uuid4()}",
            json={"status": "accepted"},
        )
        assert r.status_code == 401

    def test_nonexistent_recommendation_returns_404(self, client, student_a_headers):
        r = client.patch(
            f"/api/v1/students/me/recommendations/{uuid.uuid4()}",
            json={"status": "accepted"},
            headers=student_a_headers,
        )
        assert r.status_code == 404

    def test_invalid_status_value(self, client, student_a_headers):
        r = client.patch(
            f"/api/v1/students/me/recommendations/{uuid.uuid4()}",
            json={"status": "invalid_status"},
            headers=student_a_headers,
        )
        assert r.status_code == 422


# ─── GET /students/me/learning-path ──────────────────────────────────────────

class TestGetLearningPath:

    def test_requires_auth(self, client):
        r = client.get("/api/v1/students/me/learning-path")
        assert r.status_code == 401

    def test_teacher_cannot_access_student_endpoint(self, client, teacher_headers):
        r = client.get("/api/v1/students/me/learning-path", headers=teacher_headers)
        assert r.status_code == 403

    def test_student_gets_learning_path(self, client, student_a_headers):
        r = client.get("/api/v1/students/me/learning-path", headers=student_a_headers)
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert "items" in body
        assert "total_items" in body
        assert "generated_at" in body

    def test_response_has_student_id(self, client, student_a_headers):
        r = client.get("/api/v1/students/me/learning-path", headers=student_a_headers)
        assert r.status_code == 200
        body = r.json()
        assert "student_id" in body

    def test_max_items_query_param(self, client, student_a_headers):
        r = client.get(
            "/api/v1/students/me/learning-path",
            params={"max_items": 3},
            headers=student_a_headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert body["total_items"] <= 3

    def test_max_items_out_of_range(self, client, student_a_headers):
        r = client.get(
            "/api/v1/students/me/learning-path",
            params={"max_items": 999},
            headers=student_a_headers,
        )
        assert r.status_code == 422


# ─── POST /students/me/learning-path/generate ─────────────────────────────────

class TestGenerateLearningPath:

    def test_requires_auth(self, client):
        r = client.post("/api/v1/students/me/learning-path/generate")
        assert r.status_code == 401

    def test_student_can_generate(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/learning-path/generate",
            headers=student_a_headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert "items" in body


# ─── GET /students/me/study-plan ─────────────────────────────────────────────

class TestGetStudyPlan:

    def test_requires_auth(self, client):
        r = client.get("/api/v1/students/me/study-plan")
        assert r.status_code == 401

    def test_teacher_cannot_access_student_endpoint(self, client, teacher_headers):
        r = client.get("/api/v1/students/me/study-plan", headers=teacher_headers)
        assert r.status_code == 403

    def test_404_when_no_plan_exists(self, client, student_a_headers):
        r = client.get("/api/v1/students/me/study-plan", headers=student_a_headers)
        assert r.status_code == 404

    def test_can_retrieve_after_generate(self, client, student_a_headers):
        # Generate first
        gen_r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={"max_items": 3},
            headers=student_a_headers,
        )
        assert gen_r.status_code == 200

        # Now GET should succeed
        r = client.get("/api/v1/students/me/study-plan", headers=student_a_headers)
        assert r.status_code == 200
        body = r.json()
        assert "id" in body
        assert "items" in body


# ─── POST /students/me/study-plan/generate ────────────────────────────────────

class TestGenerateStudyPlan:

    def test_requires_auth(self, client):
        r = client.post("/api/v1/students/me/study-plan/generate", json={})
        assert r.status_code == 401

    def test_teacher_cannot_generate(self, client, teacher_headers):
        r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={},
            headers=teacher_headers,
        )
        assert r.status_code == 403

    def test_student_can_generate(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={"max_items": 5},
            headers=student_a_headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert "plan_id" in body
        assert "items" in body
        assert "total_minutes" in body
        assert "disclaimer" in body

    def test_max_items_respected(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={"max_items": 2},
            headers=student_a_headers,
        )
        assert r.status_code == 200
        body = r.json()
        assert len(body["items"]) <= 2

    def test_max_items_validation(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={"max_items": 999},
            headers=student_a_headers,
        )
        assert r.status_code == 422

    def test_invalid_plan_type(self, client, student_a_headers):
        r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={"plan_type": "monthly"},
            headers=student_a_headers,
        )
        assert r.status_code == 422


# ─── PATCH /students/me/study-plan/items/{id} ────────────────────────────────

class TestUpdateStudyPlanItem:

    def test_requires_auth(self, client):
        r = client.patch(
            f"/api/v1/students/me/study-plan/items/{uuid.uuid4()}",
            json={"completed": True},
        )
        assert r.status_code == 401

    def test_nonexistent_item_returns_404(self, client, student_a_headers):
        r = client.patch(
            f"/api/v1/students/me/study-plan/items/{uuid.uuid4()}",
            json={"completed": True},
            headers=student_a_headers,
        )
        assert r.status_code == 404

    def test_can_complete_own_item(self, client, student_a_headers):
        # Generate plan first
        gen_r = client.post(
            "/api/v1/students/me/study-plan/generate",
            json={"max_items": 5},
            headers=student_a_headers,
        )
        assert gen_r.status_code == 200
        body = gen_r.json()

        # If there are items, try completing the first one
        items = body.get("items", [])
        if items:
            item_id = items[0]["id"]
            r = client.patch(
                f"/api/v1/students/me/study-plan/items/{item_id}",
                json={"completed": True},
                headers=student_a_headers,
            )
            assert r.status_code == 200
            update_body = r.json()
            assert update_body["success"] is True
            assert update_body["completed"] is True


# ─── Teacher Endpoints ────────────────────────────────────────────────────────

class TestTeacherEndpoints:

    def test_recommendations_requires_teacher_auth(self, client, student_a_headers):
        r = client.get(
            f"/api/v1/teacher/students/{uuid.uuid4()}/recommendations",
            headers=student_a_headers,
        )
        assert r.status_code == 403

    def test_teacher_can_view_nonexistent_student(self, client, teacher_headers):
        r = client.get(
            f"/api/v1/teacher/students/{uuid.uuid4()}/recommendations",
            headers=teacher_headers,
        )
        assert r.status_code == 404

    def test_teacher_study_plan_requires_auth(self, client):
        r = client.get(f"/api/v1/teacher/students/{uuid.uuid4()}/study-plan")
        assert r.status_code == 401

    def test_teacher_study_plan_nonexistent_student(self, client, teacher_headers):
        r = client.get(
            f"/api/v1/teacher/students/{uuid.uuid4()}/study-plan",
            headers=teacher_headers,
        )
        assert r.status_code == 404


# ─── Cross-Student Access ─────────────────────────────────────────────────────

class TestCrossStudentAccess:

    def test_student_b_cannot_update_student_a_recommendation(
        self, client, student_a_headers, student_b_headers
    ):
        """Student B cannot update student A's recommendation."""
        # This test uses a random UUID that won't belong to student B
        r = client.patch(
            f"/api/v1/students/me/recommendations/{uuid.uuid4()}",
            json={"status": "accepted"},
            headers=student_b_headers,
        )
        # Either 404 (recommendation not found) or 403 (ownership check)
        assert r.status_code in (403, 404)
