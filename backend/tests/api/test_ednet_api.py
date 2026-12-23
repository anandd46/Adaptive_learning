"""
API tests for the domain-isolated EdNet-KT1 benchmark endpoints:
  - GET  /api/v1/ml/ednet/status
  - POST /api/v1/ml/ednet/predict (supports 'baseline' fallback and 'tuned' variant)
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch


_VALID_EDNET_PAYLOAD = {
    "elapsed_time": 21000.0,
    "total_attempts": 25,
    "previous_accuracy": 0.72,
    "recent_accuracy": 0.80,
    "average_response_time": 24000.0,
    "consecutive_wrong": 0,
    "question_attempt_number": 1,
    "rolling_recent_response_time": 22000.0,
    "inter_attempt_gap_seconds": 35.0,
    "session_question_index": 1,
}


def test_ednet_endpoints_require_auth(client):
    assert client.get("/api/v1/ml/ednet/status").status_code == 401
    assert client.post("/api/v1/ml/ednet/predict", json=_VALID_EDNET_PAYLOAD).status_code == 401


def test_ednet_status_and_baseline_plus_tuned_predict(client, registered_student, student_auth_headers):
    status_resp = client.get("/api/v1/ml/ednet/status", headers=student_auth_headers)
    assert status_resp.status_code == 200
    s_data = status_resp.json()["data"]
    assert s_data["domain"] == "ednet_kt1_toeic_english"
    assert s_data["available"] is True
    assert s_data["tuned_available"] is True
    assert set(s_data["available_variants"]) == {"baseline", "tuned"}
    assert s_data["model_name"] == "xgboost"
    assert s_data["tuned_model_name"] == "xgboost"
    assert s_data["tuned_threshold"] == 0.63

    # 1. Baseline variant (default / backwards compatible)
    base_resp = client.post("/api/v1/ml/ednet/predict", headers=student_auth_headers, json=_VALID_EDNET_PAYLOAD)
    assert base_resp.status_code == 200
    b_data = base_resp.json()["data"]
    assert b_data["model_variant"] == "baseline"
    assert b_data["fallback_used"] is False
    assert b_data["domain"] == "ednet_kt1_toeic_english"
    assert 0.0 <= b_data["probability_correct"] <= 1.0
    assert b_data["predicted_class"] in (0, 1)

    # 2. Explicitly select tuned Platt-calibrated variant with optional item/part metadata
    tuned_resp = client.post(
        "/api/v1/ml/ednet/predict",
        headers=student_auth_headers,
        json={
            **_VALID_EDNET_PAYLOAD,
            "model_variant": "tuned",
            "question_id": "q5012",
            "toeic_part": 5,
            "bundle_size": 1,
            "tag_count": 2,
        },
    )
    assert tuned_resp.status_code == 200
    t_data = tuned_resp.json()["data"]
    assert t_data["model_variant"] == "tuned"
    assert t_data["fallback_used"] is False
    assert t_data["calibration_method"] == "platt_sigmoid"
    assert t_data["threshold_used"] == 0.63
    assert t_data["domain"] == "ednet_kt1_toeic_english"
    assert 0.0 <= t_data["probability_correct"] <= 1.0
    assert t_data["predicted_class"] in (0, 1)
    assert "isolated from AdaptLearn Python" in t_data["disclaimer"]


def test_ednet_tuned_falls_back_cleanly_when_tuned_missing(client, registered_student, student_auth_headers, tmp_path: Path):
    from app.ml.ednet_prediction import predict_ednet_next_correctness

    res = predict_ednet_next_correctness(
        _VALID_EDNET_PAYLOAD,
        model_variant="tuned",
        tuned_dir=tmp_path / "missing_tuned",
    )
    assert res["model_variant"] == "baseline"
    assert res["fallback_used"] is True


def test_ednet_predict_rejects_leaky_and_incompatible_fields(client, registered_student, student_auth_headers):
    for bad_key, bad_val in [
        ("user_answer", "a"),
        ("correct_answer", "a"),
        ("is_correct", 1),
        ("topic_id", "abc"),
        ("model_variant", "invalid_variant"),
    ]:
        resp = client.post(
            "/api/v1/ml/ednet/predict",
            headers=student_auth_headers,
            json={**_VALID_EDNET_PAYLOAD, bad_key: bad_val},
        )
        assert resp.status_code == 422
