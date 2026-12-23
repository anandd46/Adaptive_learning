"""
Unit tests — Phase 4: Feature Engineering.

Tests cover:
  - Feature extraction from DB
  - Missing / empty data handling
  - FEATURE_COLUMNS contract
  - Numerical type enforcement
  - Determinism
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from app.ml.feature_engineering import (
    FEATURE_COLUMNS,
    _safe_float,
    extract_features_for_student_topic,
    validate_feature_dict,
)
from app.models.models import KnowledgeGap, LearnerProfile, StudentTopicMastery, Topic, Student, User


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def student_topic_ids(db_session: Session):
    """Create a minimal user → student → topic graph in the test DB."""
    user = User(email=f"ml_{uuid.uuid4()}@test.com", hashed_password="pw", role="student")
    db_session.add(user)
    db_session.flush()

    student = Student(user_id=user.id, full_name="ML Test Student")
    db_session.add(student)
    db_session.flush()

    topic = Topic(course_id=uuid.uuid4(), title="ML Test Topic")
    db_session.add(topic)
    db_session.flush()

    return student.id, topic.id


# ─── FEATURE_COLUMNS contract ─────────────────────────────────────────────────

def test_feature_columns_not_empty():
    assert len(FEATURE_COLUMNS) > 0


def test_feature_columns_are_strings():
    for col in FEATURE_COLUMNS:
        assert isinstance(col, str), f"Non-string column: {col!r}"


def test_feature_columns_no_duplicates():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))


# ─── Feature extraction with empty DB ─────────────────────────────────────────

@patch("app.ml.feature_engineering.compute_performance_features")
def test_extract_features_returns_all_columns(mock_perf, db_session, student_topic_ids):
    student_id, topic_id = student_topic_ids
    mock_perf.return_value = {
        "recent_accuracy": 0.7,
        "average_accuracy": 0.65,
        "accuracy_trend": 0.05,
        "avg_time_per_question_seconds": 45.0,
        "retry_rate": 0.1,
        "hint_usage_rate": 0.2,
        "attempt_count": 5,
    }

    features = extract_features_for_student_topic(db_session, student_id, topic_id)

    for col in FEATURE_COLUMNS:
        assert col in features, f"Missing feature column: {col}"


@patch("app.ml.feature_engineering.compute_performance_features")
def test_extract_features_all_floats(mock_perf, db_session, student_topic_ids):
    student_id, topic_id = student_topic_ids
    mock_perf.return_value = {
        "recent_accuracy": 0.8,
        "average_accuracy": 0.75,
        "accuracy_trend": 0.05,
        "avg_time_per_question_seconds": 30.0,
        "retry_rate": 0.0,
        "hint_usage_rate": 0.0,
        "attempt_count": 3,
    }

    features = extract_features_for_student_topic(db_session, student_id, topic_id)

    for col, val in features.items():
        assert isinstance(val, (int, float)), f"Non-numeric feature: {col}={val!r}"


@patch("app.ml.feature_engineering.compute_performance_features")
def test_extract_features_gap_zero_when_no_gap(mock_perf, db_session, student_topic_ids):
    student_id, topic_id = student_topic_ids
    mock_perf.return_value = {"recent_accuracy": 0.9, "average_accuracy": 0.85,
                              "accuracy_trend": 0.0, "avg_time_per_question_seconds": 25.0,
                              "retry_rate": 0.0, "hint_usage_rate": 0.0, "attempt_count": 3}

    features = extract_features_for_student_topic(db_session, student_id, topic_id)

    assert features["has_active_gap"] == 0.0
    assert features["gap_score"] == 0.0


@patch("app.ml.feature_engineering.compute_performance_features")
def test_extract_features_gap_detected(mock_perf, db_session, student_topic_ids):
    student_id, topic_id = student_topic_ids
    mock_perf.return_value = {"recent_accuracy": 0.2, "average_accuracy": 0.3,
                              "accuracy_trend": -0.1, "avg_time_per_question_seconds": 90.0,
                              "retry_rate": 0.6, "hint_usage_rate": 0.5, "attempt_count": 4}

    # Add an active KnowledgeGap
    gap = KnowledgeGap(
        student_id=student_id,
        topic_id=topic_id,
        gap_score=0.75,
        severity="high",
        is_active=True,
        confidence=0.8,
    )
    db_session.add(gap)
    db_session.flush()

    features = extract_features_for_student_topic(db_session, student_id, topic_id)

    assert features["has_active_gap"] == 1.0
    assert features["gap_score"] == pytest.approx(0.75, abs=0.001)


# ─── validate_feature_dict ────────────────────────────────────────────────────

def test_validate_feature_dict_valid():
    features = {col: 0.0 for col in FEATURE_COLUMNS}
    errors = validate_feature_dict(features)
    assert errors == []


def test_validate_feature_dict_missing_column():
    features = {col: 0.0 for col in FEATURE_COLUMNS}
    del features[FEATURE_COLUMNS[0]]
    errors = validate_feature_dict(features)
    assert any("missing" in e for e in errors)


def test_validate_feature_dict_non_numeric():
    features = {col: 0.0 for col in FEATURE_COLUMNS}
    features[FEATURE_COLUMNS[0]] = "not_a_number"
    errors = validate_feature_dict(features)
    assert any("non-numeric" in e for e in errors)


# ─── _safe_float edge cases ───────────────────────────────────────────────────

def test_safe_float_none():
    assert _safe_float(None) == 0.0


def test_safe_float_nan():
    import math
    assert _safe_float(float("nan")) == 0.0


def test_safe_float_inf():
    assert _safe_float(float("inf")) == 0.0


def test_safe_float_normal():
    assert _safe_float(0.75) == 0.75
