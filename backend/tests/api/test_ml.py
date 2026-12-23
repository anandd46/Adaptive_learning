"""
API tests — Phase 4: ML endpoints.

Tests cover:
  - GET  /api/v1/ml/models                              (teacher only)
  - POST /api/v1/ml/students/me/predict                 (student only)
  - GET  /api/v1/ml/students/me/predictions             (student only)
  - GET  /api/v1/ml/teacher/students/{id}/predictions   (teacher only)

Authentication, authorization, and validation are all tested.
"""
from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest

# ─── /ml/models ──────────────────────────────────────────────────────────────

def test_models_endpoint_requires_auth(client):
    resp = client.get("/api/v1/ml/models")
    assert resp.status_code == 401


def test_models_endpoint_student_forbidden(client, registered_student, student_auth_headers):
    resp = client.get("/api/v1/ml/models", headers=student_auth_headers)
    assert resp.status_code == 403


def test_models_endpoint_teacher_ok(client, registered_teacher, teacher_auth_headers):
    resp = client.get("/api/v1/ml/models", headers=teacher_auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert "available_models" in body["data"]
    assert isinstance(body["data"]["available_models"], list)


# ─── /ml/students/me/predict ─────────────────────────────────────────────────

def test_predict_requires_auth(client):
    resp = client.post(
        "/api/v1/ml/students/me/predict",
        json={"topic_id": str(uuid.uuid4()), "task": "mastery_classification", "model_name": "random_forest"},
    )
    assert resp.status_code == 401


def test_predict_teacher_forbidden(client, registered_teacher, teacher_auth_headers):
    resp = client.post(
        "/api/v1/ml/students/me/predict",
        json={"topic_id": str(uuid.uuid4()), "task": "mastery_classification", "model_name": "random_forest"},
        headers=teacher_auth_headers,
    )
    assert resp.status_code == 403


def test_predict_model_not_trained(client, registered_student, student_auth_headers):
    """Should return 424 if model artifact does not exist on disk."""
    with patch("app.api.v1.ml.model_exists", return_value=False):
        resp = client.post(
            "/api/v1/ml/students/me/predict",
            json={
                "topic_id": str(uuid.uuid4()),
                "task": "mastery_classification",
                "model_name": "random_forest",
            },
            headers=student_auth_headers,
        )
    assert resp.status_code == 424


def test_predict_invalid_topic_id(client, registered_student, student_auth_headers):
    """Non-UUID topic_id should fail Pydantic validation."""
    resp = client.post(
        "/api/v1/ml/students/me/predict",
        json={
            "topic_id": "not_a_uuid",
            "task": "mastery_classification",
            "model_name": "random_forest",
        },
        headers=student_auth_headers,
    )
    assert resp.status_code == 422


def test_predict_successful(client, registered_student, student_auth_headers):
    """Mock the prediction pipeline and verify response structure."""
    from app.ml.prediction import PredictionResult
    from datetime import datetime, timezone

    mock_result = PredictionResult(
        model_name="random_forest",
        model_version="20240101_000000",
        task="mastery_classification",
        student_id=str(uuid.uuid4()),
        topic_id=str(uuid.uuid4()),
        predicted_class=2,
        class_probabilities={"0": 0.1, "1": 0.2, "2": 0.5, "3": 0.15, "4": 0.05},
        prediction_score=0.5,
        feature_values={col: 0.0 for col in [
            "recent_accuracy", "average_accuracy", "accuracy_trend",
            "avg_time_per_question_seconds", "retry_rate", "hint_usage_rate",
            "attempt_count", "mastery_score", "mastery_confidence",
            "mastery_level_encoded", "engagement_score", "overall_mastery",
            "current_streak_days", "has_active_gap", "gap_score",
        ]},
    )

    with patch("app.api.v1.ml.model_exists", return_value=True), \
         patch("app.api.v1.ml.predict_for_student_topic", return_value=mock_result), \
         patch("app.api.v1.ml.persist_prediction", return_value=None):
        resp = client.post(
            "/api/v1/ml/students/me/predict",
            json={
                "topic_id": mock_result.topic_id,
                "task": "mastery_classification",
                "model_name": "random_forest",
            },
            headers=student_auth_headers,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    data = body["data"]
    assert "model_name" in data
    assert "predicted_class" in data
    assert "class_probabilities" in data
    assert "prediction_score" in data
    assert "disclaimer" in data
    assert "SYNTHETIC" in data["disclaimer"]


# ─── /ml/students/me/predictions ─────────────────────────────────────────────

def test_my_predictions_requires_auth(client):
    resp = client.get("/api/v1/ml/students/me/predictions")
    assert resp.status_code == 401


def test_my_predictions_teacher_forbidden(client, registered_teacher, teacher_auth_headers):
    resp = client.get("/api/v1/ml/students/me/predictions", headers=teacher_auth_headers)
    assert resp.status_code == 403


def test_my_predictions_student_ok(client, registered_student, student_auth_headers):
    resp = client.get("/api/v1/ml/students/me/predictions", headers=student_auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert isinstance(body["data"], list)


# ─── /ml/teacher/students/{id}/predictions ───────────────────────────────────

def test_teacher_student_predictions_requires_auth(client):
    resp = client.get(f"/api/v1/ml/teacher/students/{uuid.uuid4()}/predictions")
    assert resp.status_code == 401


def test_teacher_student_predictions_student_forbidden(client, registered_student, student_auth_headers):
    resp = client.get(
        f"/api/v1/ml/teacher/students/{uuid.uuid4()}/predictions",
        headers=student_auth_headers,
    )
    assert resp.status_code == 403


def test_teacher_student_predictions_not_found(client, registered_teacher, teacher_auth_headers):
    resp = client.get(
        f"/api/v1/ml/teacher/students/{uuid.uuid4()}/predictions",
        headers=teacher_auth_headers,
    )
    assert resp.status_code == 404
