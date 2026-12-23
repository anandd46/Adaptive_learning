"""
Dataset Preparation — Phase 4 (Machine Learning).

Builds an ML-ready dataset from all StudentTopicMastery records in the
database and applies time-aware splitting.

──────────────────────────────────────────────────────────────────────────────
TARGET DEFINITIONS
──────────────────────────────────────────────────────────────────────────────
Task A — Mastery Classification (multi-class, 5 classes)
  target_col  : "mastery_level_label"
  classes     : not_started (0), beginner (1), intermediate (2),
                advanced (3), mastered (4)
  source      : StudentTopicMastery.mastery_level  (deterministic, Phase 2)
  label       : "mastery_classification"

Task B — Learning Risk (binary)
  target_col  : "is_at_risk"
  definition  : 1 if mastery_score < 0.35 AND attempt_count >= 2
                (student has tried but remains at low mastery)
  source      : derived from StudentTopicMastery
  label       : "learning_risk"

──────────────────────────────────────────────────────────────────────────────
SPLITTING STRATEGY
──────────────────────────────────────────────────────────────────────────────
We use TEMPORAL SPLITTING based on StudentTopicMastery.last_assessed_at to
prevent future data from leaking into training.

  - Sort all records by last_assessed_at ASC
  - Split: first 70% → train, next 10% → validation, last 20% → test
  - Records with no last_assessed_at are placed in train (most conservative)

This prevents temporal leakage: the model never trains on features that
were computed using information from after the test-set timestamp.

──────────────────────────────────────────────────────────────────────────────
DATA LEAKAGE PREVENTION
──────────────────────────────────────────────────────────────────────────────
- Features come only from data that exists at or before last_assessed_at
- Target labels are derived from the SAME snapshot (mastery_level/score)
- No StandardScaler or other preprocessor is fit on test data:
  fitting happens on TRAIN only, then applied to val + test
- No student appears in more than one split (records are per student-topic,
  so multiple records for one student CAN appear in different splits —
  this is intentional; the model predicts per topic, not per student)

NOTE: With synthetic data the dataset may be too small for statistically
      reliable conclusions. All metrics produced here must be labeled
      "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS".

DATASET VERSION: 1.0
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.ml.feature_engineering import (
    FEATURE_COLUMNS,
    build_feature_matrix,
    validate_feature_dict,
)
from app.models.models import StudentTopicMastery

logger = logging.getLogger(__name__)

# ─── Dataset Metadata ────────────────────────────────────────────────────────
DATASET_VERSION = "1.0"
RANDOM_SEED = 42

TASK_MASTERY_CLASSIFICATION = "mastery_classification"
TASK_LEARNING_RISK = "learning_risk"

_MASTERY_LEVEL_MAP = {
    "not_started": 0,
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
    "mastered": 4,
}

# Thresholds for "at risk" definition (Task B)
_RISK_MASTERY_THRESHOLD = 0.35
_RISK_MIN_ATTEMPTS = 2


def load_mastery_records(db: Session) -> list[StudentTopicMastery]:
    """
    Load all StudentTopicMastery records that have at least 1 attempt.
    Records are returned sorted by last_assessed_at ASC (earliest first)
    to support temporal splitting.
    """
    records = (
        db.query(StudentTopicMastery)
        .filter(StudentTopicMastery.attempts > 0)
        .order_by(StudentTopicMastery.last_assessed_at.asc().nullsfirst())
        .all()
    )
    logger.info("Loaded %d mastery records with attempts > 0", len(records))
    return records


def build_dataset(
    db: Session,
    task: str = TASK_MASTERY_CLASSIFICATION,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """
    Build a complete ML dataset for the given task.

    Args:
        db:   Active SQLAlchemy Session.
        task: One of TASK_MASTERY_CLASSIFICATION or TASK_LEARNING_RISK.

    Returns:
        X           — pd.DataFrame of shape (n_samples, n_features)
        y           — pd.Series of target values
        metadata    — dict with dataset provenance information
    """
    if task not in (TASK_MASTERY_CLASSIFICATION, TASK_LEARNING_RISK):
        raise ValueError(f"Unknown task: {task}")

    records = load_mastery_records(db)

    if not records:
        raise ValueError(
            "No StudentTopicMastery records with attempts > 0 found. "
            "Run synthetic data generator and profile refresh first."
        )

    # Build feature matrix
    student_topic_pairs = [(r.student_id, r.topic_id) for r in records]
    features_list, ids_list = build_feature_matrix(db, student_topic_pairs)

    # Build targets
    targets = []
    valid_indices: list[int] = []

    for i, (rec, feats) in enumerate(zip(records, features_list)):
        errors = validate_feature_dict(feats)
        if errors:
            logger.warning(
                "Skipping record student=%s topic=%s due to feature errors: %s",
                rec.student_id,
                rec.topic_id,
                errors,
            )
            continue

        if task == TASK_MASTERY_CLASSIFICATION:
            label = _MASTERY_LEVEL_MAP.get(rec.mastery_level or "not_started", 0)
        else:  # TASK_LEARNING_RISK
            label = _compute_risk_label(rec)

        targets.append(label)
        valid_indices.append(i)

    if not valid_indices:
        raise ValueError("No valid samples after feature validation.")

    valid_features = [features_list[i] for i in valid_indices]
    valid_records = [records[i] for i in valid_indices]

    X = pd.DataFrame(valid_features, columns=FEATURE_COLUMNS)
    y = pd.Series(targets, name="target", dtype=int)

    # Attach index metadata (student_id, topic_id) for traceability
    X.index = pd.RangeIndex(len(X))
    y.index = pd.RangeIndex(len(y))

    # Assess class distribution
    class_counts = y.value_counts().to_dict()

    metadata = {
        "dataset_version": DATASET_VERSION,
        "task": task,
        "n_samples": len(X),
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "target_name": (
            "mastery_level (0–4)" if task == TASK_MASTERY_CLASSIFICATION
            else "is_at_risk (0|1)"
        ),
        "split_strategy": "temporal (last_assessed_at ASC: 70/10/20)",
        "random_seed": RANDOM_SEED,
        "class_distribution": class_counts,
        "data_label": "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS",
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "student_topic_ids": [
            {"student_id": str(records[i].student_id), "topic_id": str(records[i].topic_id)}
            for i in valid_indices
        ],
    }

    logger.info(
        "Dataset built: task=%s, n_samples=%d, class_dist=%s",
        task,
        len(X),
        class_counts,
    )
    return X, y, metadata


def temporal_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_frac: float = 0.70,
    val_frac: float = 0.10,
    test_frac: float = 0.20,
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series,
]:
    """
    Split features and targets using temporal order (index order).

    IMPORTANT: Caller must ensure X/y are already sorted by time before
    calling this function.  build_dataset() guarantees this ordering
    because load_mastery_records() sorts by last_assessed_at ASC.

    No shuffling is done here. This prevents temporal leakage.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    n = len(X)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:], y.iloc[val_end:]

    logger.info(
        "Temporal split: train=%d, val=%d, test=%d",
        len(X_train),
        len(X_val),
        len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def impute_missing(df: pd.DataFrame, fill_value: float = 0.0) -> pd.DataFrame:
    """
    Fill NaN values with fill_value (default 0.0).
    All features should be numeric by design; NaN is treated as 'no data'.
    """
    n_missing = df.isnull().sum().sum()
    if n_missing > 0:
        logger.info("Imputing %d missing values with %.1f", n_missing, fill_value)
    return df.fillna(fill_value)


def _compute_risk_label(rec: StudentTopicMastery) -> int:
    """
    Binary learning-risk label.

    Returns 1 (at risk) if:
      - mastery_score < _RISK_MASTERY_THRESHOLD (0.35)
      - attempts >= _RISK_MIN_ATTEMPTS (2)

    The attempt gate prevents flagging students who simply haven't
    started the topic yet, which would be trivial and misleading.
    """
    if rec.attempts < _RISK_MIN_ATTEMPTS:
        return 0
    return 1 if rec.mastery_score < _RISK_MASTERY_THRESHOLD else 0
