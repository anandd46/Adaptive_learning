"""
Research-Quality Validation Suite for EdNet-KT1 (Section 7).

Runs once verified processed Parquet splits exist:
  1. Calibration Curve reliability diagram across LR / RF / XGBoost / LightGBM
  2. Learning Curve (20%, 40%, 60%, 80%, 100% of training data)
  3. Repeated-Seed Student-Wise Stability (seeds 42, 123, 2024)
  4. Feature Ablation Experiments (Label-Free Raw vs Core-7 vs Full-10 vs +TOEIC Part)
  5. Confusion-Quadrant Error Analysis (TP/TN/FP/FN behavioral means)

Exports:
  - ml_pipeline/artifacts/ednet_kt1/research_validation_report.json
  - ml_pipeline/results/figures/calibration_curve.png
  - ml_pipeline/results/figures/learning_curve.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score, average_precision_score

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
sys.path.insert(0, str(SRC_DIR))

from feature_engineering import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    RAW_BEHAVIORAL_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from preprocess import student_wise_split  # noqa: E402


CORE_7_FEATURES = [
    "elapsed_time",
    "total_attempts",
    "previous_accuracy",
    "recent_accuracy",
    "average_response_time",
    "consecutive_wrong",
    "question_attempt_number",
]


def run_research_validation(
    processed_parquet: Path,
    splits_dir: Path,
    artifacts_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    df = pd.read_parquet(processed_parquet)
    tr_s = pd.read_parquet(splits_dir / "student_train.parquet")
    te_s = pd.read_parquet(splits_dir / "student_test.parquet")
    manifest = json.loads((artifacts_dir / "training_manifest_student.json").read_text(encoding="utf-8"))
    fcols = manifest["feature_columns"]
    X_te = te_s[fcols].fillna(0.0)
    y_te = te_s[TARGET_COLUMN].astype(int).to_numpy()

    # 1. Calibration Curve across models on held-out student_test
    cal_results: dict[str, Any] = {}
    plt.figure(figsize=(7.5, 5.5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for name, minfo in manifest["models"].items():
        if name == "dummy_baseline":
            continue
        est = joblib.load(minfo["artifact_path"])["estimator"]
        probs = est.predict_proba(X_te)[:, 1]
        prob_true, prob_pred = calibration_curve(y_te, probs, n_bins=10, strategy="uniform")
        brier = float(brier_score_loss(y_te, probs))
        plt.plot(prob_pred, prob_true, marker="o", label=f"{name} (Brier={brier:.4f})")
        cal_results[name] = {
            "brier_score": round(brier, 4),
            "mean_predicted_prob": round(float(np.mean(probs)), 4),
            "empirical_pos_rate": round(float(np.mean(y_te)), 4),
        }
    plt.xlabel("Mean Predicted Probability P(is_correct=1)")
    plt.ylabel("Fraction of Positives")
    plt.title("EdNet-KT1 Probability Calibration Curve (Student-Wise Held-Out Test)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_curve.png", dpi=150)
    plt.close()

    # 2. Learning Curve (LightGBM reference architecture over fractions of student_train)
    va_s = pd.read_parquet(splits_dir / "student_val.parquet")
    X_va = va_s[fcols].fillna(0.0)
    y_va = va_s[TARGET_COLUMN].astype(int).to_numpy()
    lc_rows = []
    fractions = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    for frac in fractions:
        n_sub = max(500, int(len(tr_s) * frac))
        sub = tr_s.iloc[:n_sub]
        clf = LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
        clf.fit(sub[fcols].fillna(0.0), sub[TARGET_COLUMN].astype(int))
        tr_auc = float(roc_auc_score(sub[TARGET_COLUMN].astype(int), clf.predict_proba(sub[fcols].fillna(0.0))[:, 1]))
        va_auc = float(roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1]))
        lc_rows.append({"fraction": frac, "n_train": n_sub, "train_roc_auc": round(tr_auc, 4), "val_roc_auc": round(va_auc, 4)})

    plt.figure(figsize=(7.5, 5))
    plt.plot([r["n_train"] for r in lc_rows], [r["train_roc_auc"] for r in lc_rows], marker="o", label="Train ROC-AUC")
    plt.plot([r["n_train"] for r in lc_rows], [r["val_roc_auc"] for r in lc_rows], marker="s", label="Validation ROC-AUC")
    plt.xlabel("Training Interactions")
    plt.ylabel("ROC-AUC")
    plt.title("EdNet-KT1 Learning Curve (LightGBM)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "learning_curve.png", dpi=150)
    plt.close()

    # 3. Repeated-Seed Stability on Disjoint Student-Wise Splits (seeds 42, 123, 2024)
    seed_metrics = []
    for sd in (42, 123, 2024):
        s_tr, _, s_te = student_wise_split(df, 0.8, 0.1, 0.1, seed=sd)
        clf = LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, num_leaves=31, random_state=sd, n_jobs=-1, verbose=-1)
        clf.fit(s_tr[fcols].fillna(0.0), s_tr[TARGET_COLUMN].astype(int))
        yp = clf.predict(s_te[fcols].fillna(0.0))
        ypr = clf.predict_proba(s_te[fcols].fillna(0.0))[:, 1]
        yt = s_te[TARGET_COLUMN].astype(int).to_numpy()
        seed_metrics.append({
            "seed": sd,
            "n_test_rows": int(len(yt)),
            "n_test_students": int(s_te["user_id"].nunique()),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(yt, ypr)), 4),
            "pr_auc": round(float(average_precision_score(yt, ypr)), 4),
        })

    seed_summary = {
        "runs": seed_metrics,
        "roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in seed_metrics])), 4),
        "roc_auc_std": round(float(np.std([r["roc_auc"] for r in seed_metrics])), 4),
        "f1_mean": round(float(np.mean([r["f1_score"] for r in seed_metrics])), 4),
        "f1_std": round(float(np.std([r["f1_score"] for r in seed_metrics])), 4),
        "accuracy_mean": round(float(np.mean([r["accuracy"] for r in seed_metrics])), 4),
        "accuracy_std": round(float(np.std([r["accuracy"] for r in seed_metrics])), 4),
    }

    # 4. Feature Ablation on Protocol B (student_train -> student_test)
    ablation_sets = [
        ("A1_raw_label_free_7", RAW_BEHAVIORAL_FEATURE_COLUMNS),
        ("A2_core_7_historical", CORE_7_FEATURES),
        ("A3_full_10_causal", MODEL_FEATURE_COLUMNS),
    ]
    if "toeic_part" in df.columns:
        ablation_sets.append(("A4_full_10_plus_toeic_part", [*MODEL_FEATURE_COLUMNS, "toeic_part"]))

    ablation_results = []
    for label, cols in ablation_sets:
        clf = LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1)
        clf.fit(tr_s[cols].fillna(0.0), tr_s[TARGET_COLUMN].astype(int))
        yp = clf.predict(te_s[cols].fillna(0.0))
        ypr = clf.predict_proba(te_s[cols].fillna(0.0))[:, 1]
        ablation_results.append({
            "ablation": label,
            "n_features": len(cols),
            "features": cols,
            "test_accuracy": round(float(accuracy_score(y_te, yp)), 4),
            "test_f1": round(float(f1_score(y_te, yp, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_te, ypr)), 4),
            "test_pr_auc": round(float(average_precision_score(y_te, ypr)), 4),
        })

    # 5. Error Analysis on Best Model predictions in student_test
    best_bundle = joblib.load(artifacts_dir / "best_ednet_kt1_model.pkl")
    best_est = best_bundle["estimator"]
    y_pred_best = best_est.predict(X_te)
    err_df = te_s.copy()
    err_df["y_true"] = y_te
    err_df["y_pred"] = y_pred_best
    quadrants = {}
    for qname, mask in [
        ("TP", (err_df["y_true"] == 1) & (err_df["y_pred"] == 1)),
        ("TN", (err_df["y_true"] == 0) & (err_df["y_pred"] == 0)),
        ("FP", (err_df["y_true"] == 0) & (err_df["y_pred"] == 1)),
        ("FN", (err_df["y_true"] == 1) & (err_df["y_pred"] == 0)),
    ]:
        sub = err_df[mask]
        quadrants[qname] = {
            "count": int(len(sub)),
            "mean_previous_accuracy": round(float(sub["previous_accuracy"].mean()), 4) if len(sub) else 0.0,
            "mean_recent_accuracy": round(float(sub["recent_accuracy"].mean()), 4) if len(sub) else 0.0,
            "mean_elapsed_ms": round(float(sub["elapsed_time"].mean()), 1) if len(sub) else 0.0,
            "mean_total_attempts": round(float(sub["total_attempts"].mean()), 1) if len(sub) else 0.0,
            "mean_consecutive_wrong": round(float(sub["consecutive_wrong"].mean()), 3) if len(sub) else 0.0,
        }

    report = {
        "calibration_analysis": cal_results,
        "learning_curve": lc_rows,
        "repeated_seed_stability": seed_summary,
        "feature_ablation": ablation_results,
        "error_analysis_quadrants": quadrants,
    }
    with open(artifacts_dir / "research_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
