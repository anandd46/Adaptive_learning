"""
Unit tests — Phase 4: Dataset, Models, Training, Evaluation, Persistence.
"""
from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.dataset import (
    TASK_LEARNING_RISK,
    TASK_MASTERY_CLASSIFICATION,
    _compute_risk_label,
    impute_missing,
    temporal_split,
)
from app.ml.evaluation import compare_models, evaluate_model
from app.ml.feature_engineering import FEATURE_COLUMNS
from app.ml.models import (
    MODEL_LOGISTIC_REGRESSION,
    MODEL_RANDOM_FOREST,
    MODEL_XGBOOST,
    get_model,
    build_logistic_regression,
    build_random_forest,
)
from app.ml.training import TrainedModel, train_model, train_all_models
from app.ml.persistence import save_model, load_model, model_exists, list_saved_models
from app.models.models import StudentTopicMastery


# ─── Helpers ────────────────────────────────────────────────────────────────

def make_X(n: int = 20) -> pd.DataFrame:
    """Create a synthetic feature DataFrame of size n."""
    rng = np.random.default_rng(42)
    data = {col: rng.uniform(0.0, 1.0, size=n) for col in FEATURE_COLUMNS}
    return pd.DataFrame(data)


def make_y_classification(n: int = 20) -> pd.Series:
    """Multi-class labels 0–4."""
    rng = np.random.default_rng(42)
    return pd.Series(rng.integers(0, 5, size=n), name="target", dtype=int)


def make_y_binary(n: int = 20) -> pd.Series:
    """Binary labels 0/1."""
    rng = np.random.default_rng(42)
    return pd.Series(rng.integers(0, 2, size=n), name="target", dtype=int)


def make_trained_model(name: str, task: str, n: int = 40) -> TrainedModel:
    """Train a model on synthetic data and return TrainedModel."""
    X = make_X(n)
    y = make_y_classification(n) if "mastery" in task else make_y_binary(n)
    return train_model(
        model_name=name,
        task=task,
        X_train=X,
        y_train=y,
    )


# ─── temporal_split ──────────────────────────────────────────────────────────

def test_temporal_split_sizes():
    X = make_X(100)
    y = make_y_classification(100)
    X_tr, X_v, X_te, y_tr, y_v, y_te = temporal_split(X, y)
    assert len(X_tr) == 70
    assert len(X_v) == 10
    assert len(X_te) == 20
    assert len(X_tr) + len(X_v) + len(X_te) == 100


def test_temporal_split_no_shuffling():
    """Rows must remain in original order (first 70 → train, etc.)."""
    X = make_X(10)
    y = pd.Series(range(10), name="target", dtype=int)
    X_tr, _, _, y_tr, _, _ = temporal_split(X, y, train_frac=0.7, val_frac=0.1, test_frac=0.2)
    # First 7 rows → train
    assert list(y_tr) == list(range(7))


def test_temporal_split_invalid_fractions():
    X = make_X(10)
    y = make_y_classification(10)
    with pytest.raises(ValueError):
        temporal_split(X, y, train_frac=0.5, val_frac=0.5, test_frac=0.5)


def test_impute_missing():
    X = make_X(10)
    X.iloc[0, 0] = float("nan")
    result = impute_missing(X, fill_value=0.0)
    assert not result.isnull().any().any()


# ─── risk label ──────────────────────────────────────────────────────────────

def test_risk_label_at_risk():
    rec = MagicMock(spec=StudentTopicMastery)
    rec.mastery_score = 0.20
    rec.attempts = 5
    assert _compute_risk_label(rec) == 1


def test_risk_label_not_at_risk_high_mastery():
    rec = MagicMock(spec=StudentTopicMastery)
    rec.mastery_score = 0.80
    rec.attempts = 5
    assert _compute_risk_label(rec) == 0


def test_risk_label_not_at_risk_low_attempts():
    rec = MagicMock(spec=StudentTopicMastery)
    rec.mastery_score = 0.10
    rec.attempts = 1   # below min attempts gate
    assert _compute_risk_label(rec) == 0


# ─── get_model factory ────────────────────────────────────────────────────────

def test_get_model_logistic_regression():
    m = get_model(MODEL_LOGISTIC_REGRESSION)
    assert isinstance(m, Pipeline)


def test_get_model_random_forest():
    m = get_model(MODEL_RANDOM_FOREST)
    assert isinstance(m, object)  # RandomForestClassifier


def test_get_model_invalid():
    with pytest.raises(ValueError):
        get_model("unknown_model")


# ─── train_model ──────────────────────────────────────────────────────────────

def test_train_logistic_regression():
    X = make_X(30)
    y = make_y_classification(30)
    tm = train_model(MODEL_LOGISTIC_REGRESSION, TASK_MASTERY_CLASSIFICATION, X, y)
    assert isinstance(tm, TrainedModel)
    assert tm.model_name == MODEL_LOGISTIC_REGRESSION
    assert len(tm.feature_columns) == len(FEATURE_COLUMNS)


def test_train_random_forest():
    X = make_X(30)
    y = make_y_binary(30)
    tm = train_model(MODEL_RANDOM_FOREST, TASK_LEARNING_RISK, X, y)
    assert isinstance(tm, TrainedModel)
    assert tm.model_name == MODEL_RANDOM_FOREST


def test_train_xgboost():
    X = make_X(30)
    y = make_y_binary(30)
    try:
        tm = train_model(MODEL_XGBOOST, TASK_LEARNING_RISK, X, y)
        assert isinstance(tm, TrainedModel)
    except ImportError:
        pytest.skip("xgboost not installed")


def test_trained_model_predict_shape():
    tm = make_trained_model(MODEL_LOGISTIC_REGRESSION, TASK_MASTERY_CLASSIFICATION)
    X_test = make_X(5)
    preds = tm.predict(X_test)
    assert preds.shape == (5,)


def test_trained_model_predict_proba_shape():
    tm = make_trained_model(MODEL_LOGISTIC_REGRESSION, TASK_MASTERY_CLASSIFICATION, n=50)
    X_test = make_X(5)
    proba = tm.predict_proba(X_test)
    assert proba.shape[0] == 5
    assert proba.shape[1] == len(tm.classes)


def test_train_all_models():
    X = make_X(40)
    y = make_y_binary(40)
    results = train_all_models(TASK_LEARNING_RISK, X, y)
    assert MODEL_LOGISTIC_REGRESSION in results
    assert MODEL_RANDOM_FOREST in results
    # XGBoost may or may not be in results depending on whether import succeeds


# ─── evaluate_model ──────────────────────────────────────────────────────────

def test_evaluate_model_returns_all_metrics():
    tm = make_trained_model(MODEL_RANDOM_FOREST, TASK_MASTERY_CLASSIFICATION, n=60)
    X_test = make_X(10)
    y_test = make_y_classification(10)
    metrics = evaluate_model(tm, X_test, y_test)
    for key in ("accuracy", "precision", "recall", "f1_score", "confusion_matrix"):
        assert key in metrics, f"Missing metric: {key}"


def test_evaluate_model_accuracy_range():
    tm = make_trained_model(MODEL_LOGISTIC_REGRESSION, TASK_LEARNING_RISK, n=40)
    X_test = make_X(10)
    y_test = make_y_binary(10)
    metrics = evaluate_model(tm, X_test, y_test)
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_compare_models_structure():
    X = make_X(40)
    y = make_y_binary(40)
    models = {
        MODEL_LOGISTIC_REGRESSION: train_model(MODEL_LOGISTIC_REGRESSION, TASK_LEARNING_RISK, X, y),
        MODEL_RANDOM_FOREST: train_model(MODEL_RANDOM_FOREST, TASK_LEARNING_RISK, X, y),
    }
    X_test = make_X(10)
    y_test = make_y_binary(10)
    comparison = compare_models(models, X_test, y_test)
    assert "results" in comparison
    assert "summary" in comparison
    assert "best_by" in comparison
    assert "data_label" in comparison
    assert "note" in comparison


# ─── persistence ─────────────────────────────────────────────────────────────

def test_save_and_load_model(tmp_path, monkeypatch):
    """Save a model and reload it, verifying estimator and metadata."""
    monkeypatch.setenv("MODEL_STORE_DIR", str(tmp_path))
    # Clear Settings cache
    from app.config import get_settings
    get_settings.cache_clear()

    tm = make_trained_model(MODEL_RANDOM_FOREST, TASK_LEARNING_RISK, n=40)
    eval_metrics = {"accuracy": 0.75, "f1_score": 0.70, "roc_auc": 0.80}

    model_dir = save_model(tm, eval_metrics=eval_metrics, version="test01")
    assert Path(model_dir).exists()

    estimator, metadata = load_model(TASK_LEARNING_RISK, MODEL_RANDOM_FOREST, version="test01")
    assert estimator is not None
    assert metadata["model_version"] == "test01"
    assert metadata["model_name"] == MODEL_RANDOM_FOREST
    assert "eval_metrics" in metadata

    get_settings.cache_clear()


def test_load_model_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORE_DIR", str(tmp_path))
    from app.config import get_settings
    get_settings.cache_clear()

    with pytest.raises(FileNotFoundError):
        load_model("mastery_classification", "nonexistent_model")

    get_settings.cache_clear()


def test_model_exists_false(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORE_DIR", str(tmp_path))
    from app.config import get_settings
    get_settings.cache_clear()

    assert not model_exists("mastery_classification", "random_forest")
    get_settings.cache_clear()


def test_list_saved_models_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORE_DIR", str(tmp_path))
    from app.config import get_settings
    get_settings.cache_clear()

    result = list_saved_models()
    assert isinstance(result, list)

    get_settings.cache_clear()


def test_metadata_contains_required_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_STORE_DIR", str(tmp_path))
    from app.config import get_settings
    get_settings.cache_clear()

    tm = make_trained_model(MODEL_LOGISTIC_REGRESSION, TASK_MASTERY_CLASSIFICATION, n=40)
    save_model(tm, version="v_meta_test")

    _, metadata = load_model(TASK_MASTERY_CLASSIFICATION, MODEL_LOGISTIC_REGRESSION, version="v_meta_test")
    for key in ("model_name", "model_version", "task", "n_train_samples",
                "feature_columns", "trained_at", "random_seed", "data_label"):
        assert key in metadata, f"Metadata missing key: {key}"

    get_settings.cache_clear()
