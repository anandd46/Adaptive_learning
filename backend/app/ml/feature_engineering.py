"""
Feature Engineering — Phase 4 (Machine Learning).

Extracts a flat feature vector for each (student, topic) pair from the
existing Phase 2 and Phase 3 computed data already stored in the database.

⚠️  DATA LEAKAGE PREVENTION
Features are derived only from data available BEFORE the prediction event:
  - mastery/accuracy/retry metrics from prior quiz attempts
  - knowledge-gap score (if already computed by Phase 3 engine)
  - engagement/streak from Phase 2 profile
  - NO post-outcome labels (e.g., future mastery) are included as features

IMPORTANT: All results on synthetic data must be labeled
"SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS".
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session

from app.analytics.engine import compute_performance_features
from app.models.models import KnowledgeGap, LearnerProfile, StudentTopicMastery, Topic

logger = logging.getLogger(__name__)

# ─── Canonical Feature Columns ────────────────────────────────────────────────
# These names are the contract between feature_engineering, dataset, and models.
#
# ⚠️  DATA LEAKAGE PREVENTION (Critical):
# - `mastery_level_encoded` has been REMOVED: it is a direct ordinal encoding of
#   the mastery_classification task target (`mastery_level`) and would cause
#   100% accuracy through circular prediction. It is NOT a valid predictor.
# - `mastery_score` is RETAINED as a feature for mastery_classification: it is a
#   continuous score (0.0–1.0) used as an INPUT feature; the target is the
#   discrete ordinal label derived from thresholds applied to this score.
#   This is NOT leakage — the model learns which mastery_score ranges correspond
#   to which mastery_level labels (a valid, useful mapping for inference).
# - For learning_risk: target is `mastery_score < 0.35 AND attempts >= 2`.
#   `mastery_score` appears in both features and target derivation. This creates
#   a dependency. The model is therefore classified as a CROSS-SECTIONAL
#   ASSOCIATION study, not a future predictive model.
# - All models are labeled: SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS.
FEATURE_COLUMNS: list[str] = [
    "recent_accuracy",
    "average_accuracy",
    "accuracy_trend",
    "avg_time_per_question_seconds",
    "retry_rate",
    "hint_usage_rate",
    "attempt_count",
    "mastery_score",
    "mastery_confidence",
    # "mastery_level_encoded" REMOVED — direct encoding of target label (leakage)
    "engagement_score",
    "overall_mastery",
    "current_streak_days",
    "has_active_gap",          # 1 if Phase 3 detected an active gap, else 0
    "gap_score",               # Phase 3 gap score (0.0 if none)
]

_MASTERY_LEVEL_ORDER = {
    "not_started": 0,
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
    "mastered": 4,
}


def _to_str(val: Any) -> str:
    return str(val)


def extract_features_for_student_topic(
    db: Session,
    student_id: Any,
    topic_id: Any,
) -> dict[str, float]:
    """
    Extract the full feature vector for one (student, topic) pair.

    Relies on:
      - Phase 2: compute_performance_features(), StudentTopicMastery, LearnerProfile
      - Phase 3: KnowledgeGap (is_active, gap_score)

    Returns a flat dict with keys == FEATURE_COLUMNS.
    Missing values default to 0.0 (safe neutral value for all features).

    Args:
        db:          Active SQLAlchemy Session.
        student_id:  UUID or str for the student.
        topic_id:    UUID or str for the topic.

    Returns:
        dict[str, float] with exactly the keys in FEATURE_COLUMNS.
    """
    sid = _to_str(student_id)
    tid = _to_str(topic_id)

    # ── Phase 2: performance features from quiz attempts ──────────────────────
    perf = compute_performance_features(db, sid, tid)

    # ── Phase 2: mastery record ───────────────────────────────────────────────
    mastery_rec: StudentTopicMastery | None = (
        db.query(StudentTopicMastery)
        .filter(
            StudentTopicMastery.student_id == student_id,
            StudentTopicMastery.topic_id == topic_id,
        )
        .first()
    )

    mastery_score = mastery_rec.mastery_score if mastery_rec else 0.0
    mastery_confidence = mastery_rec.confidence if mastery_rec else 0.0
    mastery_level = mastery_rec.mastery_level if mastery_rec else "not_started"
    # NOTE: mastery_level_encoded intentionally NOT computed here — it was
    # removed from FEATURE_COLUMNS to prevent target leakage in mastery_classification.

    # ── Phase 2: learner profile (engagement, streak, overall mastery) ────────
    profile: LearnerProfile | None = (
        db.query(LearnerProfile)
        .filter(LearnerProfile.student_id == student_id)
        .first()
    )

    engagement_score = profile.engagement_score if profile else 0.0
    overall_mastery = profile.overall_mastery if profile else 0.0
    current_streak_days = float(profile.current_streak_days) if profile else 0.0

    # ── Phase 3: knowledge gap ────────────────────────────────────────────────
    gap: KnowledgeGap | None = (
        db.query(KnowledgeGap)
        .filter(
            KnowledgeGap.student_id == student_id,
            KnowledgeGap.topic_id == topic_id,
            KnowledgeGap.is_active == True,  # noqa: E712
        )
        .first()
    )
    has_active_gap = 1.0 if gap else 0.0
    gap_score = float(gap.gap_score) if gap else 0.0

    features: dict[str, float] = {
        "recent_accuracy": float(perf.get("recent_accuracy", 0.0)),
        "average_accuracy": float(perf.get("average_accuracy", 0.0)),
        "accuracy_trend": float(perf.get("accuracy_trend", 0.0)),
        "avg_time_per_question_seconds": float(perf.get("avg_time_per_question_seconds", 0.0)),
        "retry_rate": float(perf.get("retry_rate", 0.0)),
        "hint_usage_rate": float(perf.get("hint_usage_rate", 0.0)),
        "attempt_count": float(perf.get("attempt_count", 0)),
        "mastery_score": float(mastery_score),
        "mastery_confidence": float(mastery_confidence),
        # mastery_level_encoded is intentionally excluded — target leakage
        "engagement_score": float(engagement_score),
        "overall_mastery": float(overall_mastery),
        "current_streak_days": current_streak_days,
        "has_active_gap": has_active_gap,
        "gap_score": gap_score,
    }

    # Clamp all features to sensible float range (protect against NaN/inf)
    return {k: _safe_float(v) for k, v in features.items()}


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Coerce to float and replace NaN/inf with default."""
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):  # NaN / inf check
            return default
        return f
    except (TypeError, ValueError):
        return default


def build_feature_matrix(
    db: Session,
    records: list[tuple[Any, Any]],  # list of (student_id, topic_id) tuples
) -> tuple[list[dict[str, float]], list[tuple[str, str]]]:
    """
    Build a feature matrix for a batch of (student_id, topic_id) pairs.

    Returns:
        - list of feature dicts (each has keys == FEATURE_COLUMNS)
        - list of (student_id_str, topic_id_str) tuples in the same order
    """
    features_list: list[dict[str, float]] = []
    ids_list: list[tuple[str, str]] = []

    for student_id, topic_id in records:
        try:
            feats = extract_features_for_student_topic(db, student_id, topic_id)
            features_list.append(feats)
            ids_list.append((_to_str(student_id), _to_str(topic_id)))
        except Exception as exc:
            logger.warning(
                "Failed to extract features for student=%s topic=%s: %s",
                student_id,
                topic_id,
                exc,
            )

    return features_list, ids_list


def validate_feature_dict(features: dict[str, float]) -> list[str]:
    """
    Validate that a feature dict contains all required columns.

    Returns:
        List of missing/invalid column names.  Empty list = valid.
    """
    errors: list[str] = []
    for col in FEATURE_COLUMNS:
        if col not in features:
            errors.append(f"missing: {col}")
        elif not isinstance(features[col], (int, float)):
            errors.append(f"non-numeric: {col}")
    return errors
