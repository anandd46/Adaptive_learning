"""
EdNet-KT1 Model Training & Validation-Only Hyperparameter Tuning.

Trains and compares:
  0. Dummy Majority Baseline (Simple reference floor)
  1. Logistic Regression (StandardScaler + L2 LogisticRegression)
  2. Random Forest Classifier
  3. XGBoost Classifier
  4. LightGBM Classifier (when lightgbm is installed)

Strict Rules:
  - Tunes hyperparameters and fits preprocessing pipelines ONLY on train/val (never test).
  - Never includes current user_answer, correct_answer, or is_correct in features.
  - Saves isolated versioned artifacts under ml_pipeline/artifacts/ednet_kt1/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
sys.path.insert(0, str(SRC_DIR))
from feature_engineering import MODEL_FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402


def _select_best_by_val(
    candidates: list[tuple[dict[str, Any], Any]],
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[Any, dict[str, Any], float, float]:
    """Fit each candidate on train and select best on validation (ROC-AUC + macro-F1 composite)."""
    best_est = None
    best_cfg: dict[str, Any] = {}
    best_score = -1.0
    best_dur = 0.0

    for cfg, est in candidates:
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        dur = time.perf_counter() - t0
        y_pred = est.predict(X_val)
        y_prob = est.predict_proba(X_val)[:, 1]
        val_f1_macro = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
        try:
            val_auc = float(roc_auc_score(y_val, y_prob))
        except ValueError:
            val_auc = 0.5
        score = val_auc + 0.25 * val_f1_macro
        if score > best_score:
            best_score = score
            best_est = est
            best_cfg = cfg
            best_dur = dur

    return best_est, best_cfg, best_dur, best_score


def train_and_tune_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    models_dir: Path,
    feature_cols: list[str] | None = None,
    seed: int = 42,
    split_tag: str = "chrono",
) -> dict[str, Any]:
    """Train and tune Dummy, LR, RF, XGBoost, and LightGBM on train_df using val_df only."""
    fcols = feature_cols or MODEL_FEATURE_COLUMNS
    for leak_col in ("user_answer", "correct_answer", "is_correct"):
        if leak_col in fcols:
            raise ValueError(f"Target/answer leakage detected in feature_cols: {leak_col}")

    X_tr = train_df[fcols].fillna(0.0)
    y_tr = train_df[TARGET_COLUMN].astype(int)
    X_val = val_df[fcols].fillna(0.0)
    y_val = val_df[TARGET_COLUMN].astype(int)

    pos_count = int((y_tr == 1).sum())
    neg_count = int((y_tr == 0).sum())
    scale_pos = round((neg_count / pos_count), 4) if pos_count > 0 else 1.0

    models_dir.mkdir(parents=True, exist_ok=True)
    trained_summary: dict[str, Any] = {}

    # 0. Majority Class Baseline
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    trained_summary["dummy_baseline"] = {
        "estimator": dummy,
        "hyperparameters": {"strategy": "most_frequent"},
        "train_duration_sec": round(time.perf_counter() - t0, 4),
    }

    # 1. Logistic Regression (interpretable linear baseline)
    lr_candidates = [
        (
            {"C": c, "class_weight": cw, "max_iter": 1000, "random_state": seed},
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c, class_weight=cw, max_iter=1000, random_state=seed)),
            ]),
        )
        for c in (0.1, 1.0, 10.0)
        for cw in (None, "balanced")
    ]
    lr_est, lr_cfg, lr_dur, _ = _select_best_by_val(lr_candidates, X_tr, y_tr, X_val, y_val)
    trained_summary["logistic_regression"] = {
        "estimator": lr_est,
        "hyperparameters": lr_cfg,
        "train_duration_sec": round(lr_dur, 4),
    }

    # 2. Random Forest Classifier (bounded depth for memory & generalization)
    rf_candidates = [
        (
            {
                "n_estimators": 100,
                "max_depth": md,
                "min_samples_split": 20,
                "min_samples_leaf": 10,
                "class_weight": cw,
                "random_state": seed,
            },
            RandomForestClassifier(
                n_estimators=100,
                max_depth=md,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            ),
        )
        for md in (8, 12, 16)
        for cw in (None, "balanced")
    ]
    rf_est, rf_cfg, rf_dur, _ = _select_best_by_val(rf_candidates, X_tr, y_tr, X_val, y_val)
    trained_summary["random_forest"] = {
        "estimator": rf_est,
        "hyperparameters": rf_cfg,
        "train_duration_sec": round(rf_dur, 4),
    }

    # 3. XGBoost Classifier
    if HAS_XGB:
        xgb_candidates = [
            (
                {
                    "n_estimators": 200,
                    "max_depth": md,
                    "learning_rate": lr,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_lambda": 1.0,
                    "scale_pos_weight": spw,
                    "tree_method": "hist",
                    "random_state": seed,
                },
                XGBClassifier(
                    n_estimators=200,
                    max_depth=md,
                    learning_rate=lr,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    scale_pos_weight=spw,
                    tree_method="hist",
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
            for md in (4, 6)
            for lr in (0.05, 0.1)
            for spw in (1.0, scale_pos)
        ]
        xgb_est, xgb_cfg, xgb_dur, _ = _select_best_by_val(xgb_candidates, X_tr, y_tr, X_val, y_val)
        trained_summary["xgboost"] = {
            "estimator": xgb_est,
            "hyperparameters": xgb_cfg,
            "train_duration_sec": round(xgb_dur, 4),
        }

    # 4. LightGBM Classifier
    if HAS_LGBM:
        lgbm_candidates = [
            (
                {
                    "n_estimators": 200,
                    "max_depth": md,
                    "learning_rate": lr,
                    "num_leaves": 31,
                    "class_weight": cw,
                    "random_state": seed,
                },
                LGBMClassifier(
                    n_estimators=200,
                    max_depth=md,
                    learning_rate=lr,
                    num_leaves=31,
                    class_weight=cw,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
            )
            for md in (5, -1)
            for lr in (0.05, 0.1)
            for cw in (None, "balanced")
        ]
        lgbm_est, lgbm_cfg, lgbm_dur, _ = _select_best_by_val(lgbm_candidates, X_tr, y_tr, X_val, y_val)
        trained_summary["lightgbm"] = {
            "estimator": lgbm_est,
            "hyperparameters": lgbm_cfg,
            "train_duration_sec": round(lgbm_dur, 4),
        }

    version = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    manifest: dict[str, Any] = {
        "model_version": version,
        "split_tag": split_tag,
        "feature_columns": fcols,
        "target_column": TARGET_COLUMN,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_val)),
        "train_pos_rate": round(pos_count / len(y_tr), 4) if len(y_tr) > 0 else 0.0,
        "random_seed": seed,
        "models": {},
    }

    for name, info in trained_summary.items():
        art_path = models_dir / f"{split_tag}_{name}_v{version}.pkl"
        joblib.dump(
            {
                "estimator": info["estimator"],
                "feature_columns": fcols,
                "model_name": name,
                "model_version": version,
                "domain": "ednet_kt1_toeic_english",
            },
            art_path,
        )
        manifest["models"][name] = {
            "artifact_path": str(art_path),
            "hyperparameters": info["hyperparameters"],
            "train_duration_sec": info["train_duration_sec"],
            "model_size_bytes": art_path.stat().st_size,
        }

    with open(models_dir / f"training_manifest_{split_tag}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Also store preprocessing_config.json cleanly alongside artifacts
    with open(models_dir / "preprocessing_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "scaler": "StandardScaler (applied inside Pipeline for LogisticRegression, fitted on train split only)",
                "missing_value_imputation": "0.0 for initial attempts (pre-history defaults)",
                "feature_columns": fcols,
                "target_column": TARGET_COLUMN,
                "random_seed": seed,
            },
            f,
            indent=2,
        )

    return trained_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EdNet-KT1 models on preprocessed splits.")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "data" / "splits")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1")
    parser.add_argument("--split-tag", type=str, default="chrono", choices=["chrono", "student"])
    args = parser.parse_args()

    tr_path = args.splits_dir / f"{args.split_tag}_train.parquet"
    va_path = args.splits_dir / f"{args.split_tag}_val.parquet"
    if not tr_path.exists() or not va_path.exists():
        print(f"BLOCKER: Preprocessed split files not found ({tr_path}). Run preprocess.py with verified questions.csv first.", file=sys.stderr)
        sys.exit(2)

    train_df = pd.read_parquet(tr_path)
    val_df = pd.read_parquet(va_path)
    train_and_tune_models(train_df, val_df, args.models_dir, split_tag=args.split_tag)


if __name__ == "__main__":
    main()
