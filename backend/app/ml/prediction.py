"""
Prediction Service — Phase 4 (Machine Learning).

Loads a trained model and generates predictions for a given (student, topic) pair,
then optionally persists the prediction to the ModelPrediction database table.

IMPORTANT TERMINOLOGY DISTINCTIONS:
  - model_probability:  Raw softmax output from the model. NOT calibrated.
  - predicted_class:    The argmax class label.
  - prediction_score:   Normalized float in [0, 1] representing predicted
                        class as a fraction of the max class index.
  - model_version:      Version tag from the saved artifact.

These quantities are kept strictly separate and must NOT be conflated with:
  - recommendation_score (Phase 5)
  - confidence (reserved for calibrated estimates)
  - evidence_strength (Phase 3 / Phase 8)
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.ml.dataset import TASK_MASTERY_CLASSIFICATION, TASK_LEARNING_RISK
from app.ml.feature_engineering import (
    FEATURE_COLUMNS,
    extract_features_for_student_topic,
    validate_feature_dict,
)
from app.ml.persistence import load_model, model_exists
from app.models.models import ModelPrediction

logger = logging.getLogger(__name__)

# Public model version string included in prediction records
_DEFAULT_VERSION = "latest"


class PredictionResult:
    """
    Value object wrapping a single prediction.

    Attributes:
        model_name:        Model that generated this prediction.
        model_version:     Model version string from artifact.
        task:              Prediction task identifier.
        student_id:        UUID string of the student.
        topic_id:          UUID string of the topic (may be None).
        predicted_class:   Integer class label.
        class_probabilities: Dict mapping class label → model probability.
        prediction_score:  Float representation (predicted class / max class).
        feature_values:    Dict of input features used.
        predicted_at:      UTC datetime of prediction.
        disclaimer:        Always "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"
                           until real data is available.
    """

    def __init__(
        self,
        model_name: str,
        model_version: str,
        task: str,
        student_id: str,
        topic_id: str | None,
        predicted_class: int,
        class_probabilities: dict[str, float],
        prediction_score: float,
        feature_values: dict[str, float],
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.task = task
        self.student_id = student_id
        self.topic_id = topic_id
        self.predicted_class = predicted_class
        self.class_probabilities = class_probabilities
        self.prediction_score = prediction_score
        self.feature_values = feature_values
        self.predicted_at = datetime.now(tz=timezone.utc)
        self.disclaimer = "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "task": self.task,
            "student_id": self.student_id,
            "topic_id": self.topic_id,
            "predicted_class": self.predicted_class,
            "class_probabilities": self.class_probabilities,
            "prediction_score": self.prediction_score,
            "feature_values": self.feature_values,
            "predicted_at": self.predicted_at.isoformat(),
            "disclaimer": self.disclaimer,
        }


def predict_for_student_topic(
    db: Session,
    student_id: Any,
    topic_id: Any,
    task: str = TASK_MASTERY_CLASSIFICATION,
    model_name: str = "random_forest",
    version: str = _DEFAULT_VERSION,
) -> PredictionResult:
    """
    Generate a prediction for one (student, topic) pair.

    Steps:
      1. Extract features from Phase 2/3 data already in the DB.
      2. Load the saved model artifact from disk.
      3. Run prediction.
      4. Return a structured PredictionResult.

    Args:
        db:          Active SQLAlchemy Session (read-only use).
        student_id:  UUID or str of the student.
        topic_id:    UUID or str of the topic.
        task:        Prediction task identifier.
        model_name:  Which model to use.
        version:     Model version ("latest" or explicit version tag).

    Returns:
        PredictionResult

    Raises:
        FileNotFoundError:  If no trained model exists for the given task/model.
        ValueError:         If feature extraction or validation fails.
    """
    sid = str(student_id)
    tid = str(topic_id)

    if not model_exists(task, model_name):
        raise FileNotFoundError(
            f"No trained model found for task={task!r} model={model_name!r}. "
            "Train and save the model first via the ML training pipeline."
        )

    # ── 1. Extract features ────────────────────────────────────────────────
    features = extract_features_for_student_topic(db, student_id, topic_id)
    errors = validate_feature_dict(features)
    if errors:
        raise ValueError(f"Feature validation failed: {errors}")

    # ── 2. Load model ──────────────────────────────────────────────────────
    estimator, metadata = load_model(task, model_name, version=version)
    actual_version: str = metadata.get("model_version", version)
    feature_columns: list[str] = metadata.get("feature_columns", FEATURE_COLUMNS)
    classes: list[int] = [int(c) for c in metadata.get("classes", [])]

    # ── 3. Build input DataFrame ───────────────────────────────────────────
    X = pd.DataFrame([{col: features.get(col, 0.0) for col in feature_columns}])

    # ── 4. Predict ─────────────────────────────────────────────────────────
    y_pred_arr = estimator.predict(X)
    predicted_class = int(y_pred_arr[0])

    # Class probabilities
    class_probabilities: dict[str, float] = {}
    try:
        proba_arr = estimator.predict_proba(X)[0]
        for cls, prob in zip(classes, proba_arr):
            class_probabilities[str(cls)] = round(float(prob), 6)
    except Exception:
        class_probabilities = {str(predicted_class): 1.0}

    # prediction_score: predicted_class / max_class for normalization
    max_class = max(classes) if classes else 1
    prediction_score = round(predicted_class / max(max_class, 1), 4)

    logger.info(
        "Prediction: student=%s topic=%s task=%s model=%s → class=%d score=%.4f",
        sid,
        tid,
        task,
        model_name,
        predicted_class,
        prediction_score,
    )

    return PredictionResult(
        model_name=model_name,
        model_version=actual_version,
        task=task,
        student_id=sid,
        topic_id=tid,
        predicted_class=predicted_class,
        class_probabilities=class_probabilities,
        prediction_score=prediction_score,
        feature_values=features,
    )


def persist_prediction(
    db: Session,
    result: PredictionResult,
) -> ModelPrediction:
    """
    Store a PredictionResult in the ModelPrediction table.

    Commits the session.

    Args:
        db:      Active SQLAlchemy Session.
        result:  PredictionResult to persist.

    Returns:
        The newly created ModelPrediction ORM object.
    """
    record = ModelPrediction(
        student_id=uuid.UUID(result.student_id),
        topic_id=uuid.UUID(result.topic_id) if result.topic_id else None,
        model_name=result.model_name,
        model_version=result.model_version,
        prediction_type=result.task,
        predicted_value=float(result.prediction_score),
        feature_values={
            "features": result.feature_values,
            "class_probabilities": result.class_probabilities,
            "predicted_class": result.predicted_class,
            "disclaimer": result.disclaimer,
        },
        predicted_at=result.predicted_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    logger.info(
        "Persisted prediction: id=%s student=%s model=%s",
        record.id,
        result.student_id,
        result.model_name,
    )
    return record
