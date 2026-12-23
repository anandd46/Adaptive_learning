"""
Model Evaluation — Phase 4 (Machine Learning).

Computes classification metrics on a test or validation set and produces
structured comparison results.

⚠️  RESULTS INTEGRITY
All metric values are produced by executing actual sklearn metric functions.
No results are fabricated or estimated.  On synthetic data, these results
must be labeled "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS".
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.ml.training import TrainedModel

logger = logging.getLogger(__name__)


def evaluate_model(
    model: TrainedModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    average: str = "weighted",
) -> dict[str, Any]:
    """
    Evaluate a TrainedModel on held-out test data.

    Metrics computed:
      - accuracy
      - precision (weighted by default)
      - recall    (weighted by default)
      - f1_score  (weighted by default)
      - roc_auc   (one-vs-rest, if predict_proba is available)
      - confusion_matrix (as nested list)

    Args:
        model:   TrainedModel instance.
        X_test:  Test feature DataFrame.
        y_test:  Ground-truth target Series.
        average: Averaging strategy for multi-class metrics.

    Returns:
        dict with metric names as keys and metric values as values.
        Includes model metadata and the data_label disclaimer.
    """
    y_pred = model.predict(X_test)

    # Per-class F1/precision/recall
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    metrics: dict[str, Any] = {
        "model_name": model.model_name,
        "task": model.task,
        "n_test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average=average, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average=average, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": report_dict,
        "classes": model.classes,
        "data_label": "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS",
    }

    # ROC-AUC: only meaningful with predict_proba and ≥ 2 classes
    try:
        y_proba = model.predict_proba(X_test)
        n_classes = len(model.classes)
        if n_classes == 2:
            # binary: use probability of positive class
            metrics["roc_auc"] = float(
                roc_auc_score(y_test, y_proba[:, 1])
            )
        else:
            metrics["roc_auc"] = float(
                roc_auc_score(
                    y_test,
                    y_proba,
                    multi_class="ovr",
                    average=average,
                    labels=model.classes,
                )
            )
    except Exception as exc:
        logger.warning("ROC-AUC not computed for %s: %s", model.model_name, exc)
        metrics["roc_auc"] = None

    logger.info(
        "Evaluated %s: accuracy=%.4f f1=%.4f roc_auc=%s",
        model.model_name,
        metrics["accuracy"],
        metrics["f1_score"],
        metrics["roc_auc"],
    )
    return metrics


def compare_models(
    models: dict[str, TrainedModel],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    average: str = "weighted",
) -> dict[str, Any]:
    """
    Evaluate all models and produce a structured comparison.

    The comparison identifies which model scored highest on each metric,
    but does NOT automatically declare a winner — the research evaluation
    must make that determination using appropriate statistical tests.

    Args:
        models:  dict mapping model_name → TrainedModel.
        X_test:  Test feature DataFrame.
        y_test:  Ground-truth target Series.
        average: Averaging strategy for multi-class metrics.

    Returns:
        dict with:
          "results"   — dict of {model_name: metric_dict}
          "summary"   — pd.DataFrame-like list of rows for easy comparison
          "best_by"   — dict identifying top model per metric
          "data_label"— data disclaimer
    """
    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_test, y_test, average=average)

    # Build summary rows
    scalar_metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    summary_rows = []
    for name, r in results.items():
        row = {"model": name}
        for m in scalar_metrics:
            row[m] = r.get(m)
        summary_rows.append(row)

    # Identify highest per metric (None values are excluded)
    best_by: dict[str, str | None] = {}
    for m in scalar_metrics:
        best_name = None
        best_val = -1.0
        for name, r in results.items():
            val = r.get(m)
            if val is not None and val > best_val:
                best_val = val
                best_name = name
        best_by[m] = best_name

    comparison = {
        "results": results,
        "summary": summary_rows,
        "best_by": best_by,
        "data_label": "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS",
        "note": (
            "best_by identifies the highest-scoring model on each metric. "
            "It does NOT constitute a validated research conclusion. "
            "Statistical testing is required with real participant data."
        ),
    }

    logger.info("Model comparison complete. best_by: %s", best_by)
    return comparison
