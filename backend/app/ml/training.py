"""
Model Training — Phase 4 (Machine Learning).

Orchestrates fitting each classifier on the training set and returning a
TrainedModel container that carries the estimator together with metadata.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.ml.dataset import DATASET_VERSION, RANDOM_SEED
from app.ml.models import ALL_MODELS, get_model

logger = logging.getLogger(__name__)


class TrainedModel:
    """
    Container for a fitted sklearn-compatible estimator plus its training metadata.

    Attributes:
        model_name:       Short identifier string (e.g. "random_forest").
        task:             "mastery_classification" or "learning_risk".
        estimator:        The fitted sklearn estimator / Pipeline.
        feature_columns:  List of feature names the model was trained on.
        classes:          Array of class labels the estimator knows about.
        train_metadata:   Dict with training provenance.
    """

    def __init__(
        self,
        model_name: str,
        task: str,
        estimator: Any,
        feature_columns: list[str],
        classes: list[int],
        train_metadata: dict[str, Any],
    ) -> None:
        self.model_name = model_name
        self.task = task
        self.estimator = estimator
        self.feature_columns = feature_columns
        self.classes = classes
        self.train_metadata = train_metadata

    def __repr__(self) -> str:
        return (
            f"TrainedModel(name={self.model_name!r}, task={self.task!r}, "
            f"n_features={len(self.feature_columns)})"
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels for X."""
        return self.estimator.predict(X[self.feature_columns])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return class probability array for X.

        IMPORTANT: These are raw model probabilities — NOT calibrated
        confidence scores.  They should not be presented as 'confidence'
        unless the model has been explicitly calibrated and validated.
        """
        return self.estimator.predict_proba(X[self.feature_columns])


def train_model(
    model_name: str,
    task: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    dataset_version: str = DATASET_VERSION,
    random_seed: int = RANDOM_SEED,
    model_kwargs: dict[str, Any] | None = None,
) -> TrainedModel:
    """
    Fit a single model on the training data.

    Args:
        model_name:      One of ALL_MODELS.
        task:            Task identifier string.
        X_train:         Training feature DataFrame.
        y_train:         Training target Series.
        dataset_version: For metadata tracking.
        random_seed:     For metadata tracking (model seed is set in get_model).
        model_kwargs:    Optional hyperparameter overrides forwarded to get_model().

    Returns:
        TrainedModel instance.
    """
    if model_name not in ALL_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {ALL_MODELS}")

    kwargs = model_kwargs or {}
    estimator = get_model(model_name, **kwargs)

    logger.info(
        "Training %s on task=%s, n_train=%d, n_features=%d",
        model_name,
        task,
        len(X_train),
        len(X_train.columns),
    )

    estimator.fit(X_train, y_train)

    classes = (
        list(estimator.classes_)
        if hasattr(estimator, "classes_")
        else sorted(y_train.unique().tolist())
    )

    metadata: dict[str, Any] = {
        "model_name": model_name,
        "task": task,
        "dataset_version": dataset_version,
        "random_seed": random_seed,
        "n_train_samples": int(len(X_train)),
        "n_features": len(X_train.columns),
        "feature_columns": list(X_train.columns),
        "classes": [int(c) for c in classes],
        "trained_at": datetime.now(tz=timezone.utc).isoformat(),
        "data_label": "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS",
    }

    logger.info("Training complete for %s.", model_name)
    return TrainedModel(
        model_name=model_name,
        task=task,
        estimator=estimator,
        feature_columns=list(X_train.columns),
        classes=[int(c) for c in classes],
        train_metadata=metadata,
    )


def train_all_models(
    task: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    dataset_version: str = DATASET_VERSION,
    random_seed: int = RANDOM_SEED,
) -> dict[str, TrainedModel]:
    """
    Train all three models (LR, RF, XGB) for the given task.

    Returns:
        dict mapping model_name → TrainedModel.
    """
    trained: dict[str, TrainedModel] = {}
    for name in ALL_MODELS:
        try:
            trained[name] = train_model(
                model_name=name,
                task=task,
                X_train=X_train,
                y_train=y_train,
                dataset_version=dataset_version,
                random_seed=random_seed,
            )
        except Exception as exc:
            logger.error("Failed to train %s: %s", name, exc)
    return trained
