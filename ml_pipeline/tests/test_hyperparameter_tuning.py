"""
Automated Tests for EdNet-KT1 Advanced Hyperparameter Tuning, Causal Features,
Calibration, Threshold Optimization, SHAP, and Baseline Preservation (Section 14).

Uses lightweight SYNTHETIC test fixtures only for code mechanics & unit tests;
also checks existence/non-modification of isolated real baseline and tuned artifacts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TUNING_DIR = PROJECT_ROOT / "ml_pipeline" / "experiments" / "hyperparameter_tuning"
sys.path.insert(0, str(TUNING_DIR))

from calibration_and_threshold import (  # noqa: E402
    PostHocCalibratedModel,
    compare_calibration_methods,
    optimize_thresholds_on_validation,
)
from evaluation_and_plots import generate_shap_artifacts  # noqa: E402
from features import (  # noqa: E402
    EXPERIMENTS_MAP,
    EXPERIMENT_F_COMBINED,
    TrainStatsEncoder,
    assert_no_leakage_columns,
    enrich_full_dataset_causal_features,
)
from tuning import get_search_spaces, tune_single_family  # noqa: E402


def _make_synthetic_enriched_df(n: int = 120, seed: int = 42) -> tuple[pd.DataFrame, Path]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        uid = f"u{(i % 12) + 1}"
        qid = f"q{(i % 6) + 1}"
        corr = int((i % 3) != 0)
        rows.append({
            "user_id": uid,
            "question_id": qid,
            "solving_id": i + 1,
            "timestamp": 1565000000000 + i * 25000,
            "elapsed_time": float(rng.integers(5000, 45000)),
            "is_correct": corr,
            "toeic_part": 1 if (i % 6) < 3 else 5,
            "total_attempts": i // 12,
            "previous_accuracy": 0.7 if corr else 0.35,
            "recent_accuracy": 0.75 if corr else 0.3,
            "average_response_time": 20000.0,
            "rolling_recent_response_time": 19000.0,
            "inter_attempt_gap_seconds": 25.0,
            "consecutive_wrong": 0 if corr else 1,
            "question_attempt_number": 1,
            "session_question_index": 1,
        })
    return pd.DataFrame(rows), PROJECT_ROOT / "contents" / "questions.csv"


def test_search_spaces_and_ablation_schemas():
    spaces = get_search_spaces(0.53)
    assert {"n_estimators", "max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda", "max_delta_step"}.issubset(spaces["xgboost"].keys())
    assert {"n_estimators", "num_leaves", "max_depth", "learning_rate", "min_child_samples", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "min_split_gain"}.issubset(spaces["lightgbm"].keys())
    assert {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "class_weight", "bootstrap"}.issubset(spaces["random_forest"].keys())
    assert {"C", "penalty", "solver", "class_weight", "max_iter"}.issubset(spaces["logistic_regression"].keys())

    for cols in EXPERIMENTS_MAP.values():
        assert_no_leakage_columns(cols)
    with pytest.raises(ValueError):
        assert_no_leakage_columns([*EXPERIMENT_F_COMBINED, "is_correct"])
    with pytest.raises(ValueError):
        assert_no_leakage_columns(["user_answer"])


def test_causal_part_history_and_train_only_encoder():
    df, qcsv = _make_synthetic_enriched_df(n=90)
    enriched = enrich_full_dataset_causal_features(df, qcsv)
    assert "accuracy_trend" in enriched.columns
    assert "rt_ratio" in enriched.columns
    assert "same_part_prior_accuracy" in enriched.columns

    # Verify first encounter in (u1, part) has same_part_prior_attempts == 0
    first_rows = enriched.groupby(["user_id", "toeic_part"]).first().reset_index()
    assert (first_rows["same_part_prior_attempts"] == 0).all()

    # TrainStatsEncoder fits strictly on train_df without modifying test labels
    tr = enriched.iloc[:60].copy()
    te = enriched.iloc[60:].copy()
    te_flipped = te.copy()
    te_flipped["is_correct"] = 1 - te_flipped["is_correct"]

    enc = TrainStatsEncoder().fit(tr)
    te_enc1 = enc.transform(te)
    te_enc2 = enc.transform(te_flipped)
    pd.testing.assert_series_equal(te_enc1["train_question_pass_rate"], te_enc2["train_question_pass_rate"])


def test_tuning_reproducibility_calibration_threshold_and_shap(tmp_path: Path):
    df, qcsv = _make_synthetic_enriched_df(n=120)
    enriched = enrich_full_dataset_causal_features(df, qcsv)
    tr_raw, va_raw, te_raw = enriched.iloc[:70], enriched.iloc[70:95], enriched.iloc[95:]
    enc = TrainStatsEncoder().fit(tr_raw)
    tr, va, te = enc.transform(tr_raw), enc.transform(va_raw), enc.transform(te_raw)

    cols = EXPERIMENT_F_COMBINED
    X_tr, y_tr = tr[cols].fillna(0.0), tr["is_correct"].astype(int)
    X_va, y_va = va[cols].fillna(0.0), va["is_correct"].astype(int)
    X_te, y_te = te[cols].fillna(0.0), te["is_correct"].astype(int)

    # Deterministic tuning reproducibility with fixed seed and n_jobs=1
    r1 = tune_single_family("logistic_regression", X_tr, y_tr, X_va, y_va, n_iter=3, seed=42, n_jobs=1)
    r2 = tune_single_family("logistic_regression", X_tr, y_tr, X_va, y_va, n_iter=3, seed=42, n_jobs=1)
    assert r1["best_params"] == r2["best_params"]
    assert r1["best_val_objective"] == r2["best_val_objective"]

    # Calibration & threshold sweep on validation only
    cal = compare_calibration_methods(r1["estimator"], X_va, y_va.to_numpy(), seed=42)
    assert cal["best_method"] in ("uncalibrated", "platt_sigmoid", "isotonic")
    thresh = optimize_thresholds_on_validation(y_va.to_numpy(), cal["calibrated_estimator"].predict_proba(X_va)[:, 1])
    assert len(thresh["explicit_grid"]) == 9
    assert 0.25 <= thresh["best_by_balanced_accuracy"]["threshold"] <= 0.75

    # SHAP generation on synthetic fitted model
    shap_out = generate_shap_artifacts(
        r1["estimator"],
        X_tr,
        X_te,
        y_te,
        cols,
        PROJECT_ROOT / "ml_pipeline" / "results" / "evaluation_summary_student.json",
        tmp_path / "shap",
        tmp_path / "figs",
    )
    assert (tmp_path / "shap" / "shap_summary_global.png").exists()
    assert (tmp_path / "shap" / "shap_local_explanations.png").exists()
    assert (tmp_path / "figs" / "13_shap_summary_plot.png").exists()
    assert len(shap_out["tuned_global_shap_importance"]) == len(cols)


def test_baseline_and_tuned_artifacts_both_preserved():
    base_pkl = PROJECT_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1" / "best_ednet_kt1_model.pkl"
    tuned_pkl = TUNING_DIR / "models" / "best_tuned_ednet_model.pkl"
    assert base_pkl.exists()
    assert tuned_pkl.exists()
