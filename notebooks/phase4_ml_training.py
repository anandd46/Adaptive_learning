#!/usr/bin/env python3
"""
Phase 4 — Machine Learning Training & Evaluation Script.

⚠️  ALL RESULTS BELOW ARE PRODUCED FROM SYNTHETIC/DEMO DATA.
    Label on every result: "SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"
    Do NOT interpret these metrics as real-world performance benchmarks.

Usage (from project root):
    python notebooks/phase4_ml_training.py

Prerequisites:
    1. Backend must be installed:  pip install -r backend/requirements.txt
    2. Synthetic data generated:   python scripts/generate_synthetic_data.py
    3. Database running and seed data loaded via:
         python scripts/generate_synthetic_data.py --students 50

This script demonstrates:
  1. Dataset loading from the database
  2. Feature preparation
  3. Target preparation (mastery classification + learning risk)
  4. Temporal train/validation/test split
  5. Logistic Regression training (interpretable baseline)
  6. Random Forest training
  7. XGBoost training
  8. Model evaluation (accuracy, F1, ROC-AUC, confusion matrix)
  9. Model comparison
  10. Saving model artifacts with versioned metadata
  11. Prediction example
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running from project root
_BACKEND = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(_BACKEND))

# ── Set up test DB URL if not already set ───────────────────────────────────
# Override with your real DB URL for actual (non-synthetic) runs.
_DB_URL = os.environ.get(
    "DATABASE_URL",
    "sqlite:///./backend/test.db",
)
os.environ.setdefault("DATABASE_URL", _DB_URL)
os.environ.setdefault("SECRET_KEY", "notebook_secret_key")
os.environ.setdefault("JWT_SECRET_KEY", "notebook_jwt_secret_key_long_enough")
os.environ.setdefault("LLM_PROVIDER", "local")

import json
import pprint

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# ── ML pipeline imports ──────────────────────────────────────────────────────
from app.ml.dataset import (
    DATASET_VERSION,
    TASK_LEARNING_RISK,
    TASK_MASTERY_CLASSIFICATION,
    build_dataset,
    impute_missing,
    temporal_split,
)
from app.ml.evaluation import compare_models, evaluate_model
from app.ml.persistence import list_saved_models, save_model
from app.ml.training import train_all_models

DISCLAIMER = "\n⚠️  SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS\n"

# ────────────────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_task(db_session, task: str) -> None:
    """Run the full ML pipeline for one task."""
    section(f"TASK: {task.upper()}")
    print(DISCLAIMER)

    # ── 1. Build dataset ─────────────────────────────────────────────────────
    print("[1] Building dataset...")
    try:
        X, y, metadata = build_dataset(db_session, task=task)
    except ValueError as exc:
        print(f"    ✗ Could not build dataset: {exc}")
        print("    → Run the synthetic data generator first:")
        print("      python scripts/generate_synthetic_data.py")
        return

    print(f"    Samples : {metadata['n_samples']}")
    print(f"    Features: {metadata['n_features']}")
    print(f"    Target  : {metadata['target_name']}")
    print(f"    Class distribution: {metadata['class_distribution']}")
    print(f"    Split strategy: {metadata['split_strategy']}")
    print(DISCLAIMER)

    # ── 2. Missing value imputation ──────────────────────────────────────────
    print("[2] Imputing missing values (fill=0.0)...")
    X = impute_missing(X, fill_value=0.0)

    # ── 3. Temporal split ────────────────────────────────────────────────────
    print("[3] Temporal train/val/test split (70/10/20)...")
    X_train, X_val, X_test, y_train, y_val, y_test = temporal_split(X, y)
    print(f"    train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    if len(X_train) < 5 or len(X_test) < 2:
        print(
            "    ✗ Dataset too small for meaningful ML evaluation.\n"
            "      Generate more synthetic data: "
            "--students 200 or use a real dataset."
        )
        return

    # ── 4. Train all models ──────────────────────────────────────────────────
    print("[4] Training Logistic Regression, Random Forest, XGBoost...")
    trained_models = train_all_models(
        task=task,
        X_train=X_train,
        y_train=y_train,
        dataset_version=DATASET_VERSION,
    )
    print(f"    Trained: {list(trained_models.keys())}")

    # ── 5. Evaluate on validation set ────────────────────────────────────────
    print("\n[5] Validation set evaluation:")
    for name, model in trained_models.items():
        val_metrics = evaluate_model(model, X_val, y_val)
        print(
            f"    {name:30s} acc={val_metrics['accuracy']:.4f}  "
            f"f1={val_metrics['f1_score']:.4f}  "
            f"roc_auc={val_metrics['roc_auc']}"
        )

    # ── 6. Evaluate on test set ───────────────────────────────────────────────
    print(f"\n[6] Test set comparison: {DISCLAIMER}")
    comparison = compare_models(trained_models, X_test, y_test)

    print("    Summary:")
    for row in comparison["summary"]:
        print(
            f"      {row['model']:30s}  "
            f"acc={row.get('accuracy', 'N/A')}  "
            f"f1={row.get('f1_score', 'N/A')}  "
            f"roc_auc={row.get('roc_auc', 'N/A')}"
        )
    print(f"    Best by accuracy : {comparison['best_by'].get('accuracy')}")
    print(f"    Best by f1_score : {comparison['best_by'].get('f1_score')}")
    print(f"    Note: {comparison['note']}")
    print(DISCLAIMER)

    # ── 7. Save model artifacts ───────────────────────────────────────────────
    print("[7] Saving model artifacts...")
    for name, model in trained_models.items():
        test_metrics = comparison["results"].get(name, {})
        model_dir = save_model(model, eval_metrics=test_metrics)
        print(f"    Saved: {name} → {model_dir}")

    # ── 8. Prediction example ─────────────────────────────────────────────────
    print("\n[8] Prediction example (using Random Forest on first test sample):")
    if "random_forest" in trained_models and len(X_test) > 0:
        rf = trained_models["random_forest"]
        sample = X_test.iloc[[0]]
        pred_class = rf.predict(sample)[0]
        pred_proba = rf.predict_proba(sample)[0]
        true_class = y_test.iloc[0]
        print(f"    True class       : {true_class}")
        print(f"    Predicted class  : {pred_class}")
        print(f"    Class proba      : {pred_proba.round(4).tolist()}")
        print(f"    ⚠️  These are raw model probabilities, NOT confidence scores.")
        print(DISCLAIMER)


def main() -> None:
    section("PHASE 4 — ML TRAINING SCRIPT")
    print(DISCLAIMER)
    print(f"Database: {_DB_URL}")
    print(f"Dataset version: {DATASET_VERSION}")

    # ── Connect to database ──────────────────────────────────────────────────
    connect_args = {"check_same_thread": False} if "sqlite" in _DB_URL else {}
    engine = create_engine(_DB_URL, connect_args=connect_args)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with SessionLocal() as db:
        # Task A: Mastery Classification
        run_task(db, TASK_MASTERY_CLASSIFICATION)

        # Task B: Learning Risk
        run_task(db, TASK_LEARNING_RISK)

    # ── Show saved models ────────────────────────────────────────────────────
    section("SAVED MODELS (Registry)")
    saved = list_saved_models()
    if saved:
        for m in saved:
            print(
                f"  {m['task']:30s} {m['model_name']:25s} v{m['model_version']} "
                f"→ acc={m.get('eval_metrics_summary', {}).get('accuracy')}"
            )
    else:
        print("  No models saved yet.")

    print("\n" + "=" * 70)
    print("  Training complete.")
    print(DISCLAIMER)
    print("=" * 70)


if __name__ == "__main__":
    main()
