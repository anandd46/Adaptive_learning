"""
Evaluation, Student-Level Cluster Bootstrap CIs, SHAP Explanations,
and 15 Publication-Quality Visualizations for EdNet-KT1 HPO Experiments
(Sections 8, 9, 10, 12).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from calibration_and_threshold import compute_ece


def student_cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    user_ids: np.ndarray | None,
    threshold: float = 0.5,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute 95% CIs using student-level cluster bootstrap when user_ids exist
    (Protocol B unseen students), or interaction bootstrap otherwise.
    """
    rng = np.random.default_rng(seed)
    y_pred = (y_prob >= threshold).astype(int)

    if user_ids is not None and len(np.unique(user_ids)) >= 30:
        # Build list of index slices per student for O(1) cluster resampling
        order = np.argsort(user_ids, kind="mergesort")
        u_sorted = user_ids[order]
        _, splits = np.unique(u_sorted, return_index=True)
        clusters = np.split(order, splits[1:])
        n_c = len(clusters)
        method = f"student_cluster_bootstrap_{n_c}_students"

        accs, f1s, baccs, aucs = [], [], [], []
        for _ in range(n_boot):
            chosen_clusters = rng.integers(0, n_c, size=n_c)
            idx = np.concatenate([clusters[ci] for ci in chosen_clusters])
            yt, yp, ypr = y_true[idx], y_pred[idx], y_prob[idx]
            accs.append(accuracy_score(yt, yp))
            f1s.append(f1_score(yt, yp, zero_division=0))
            baccs.append(balanced_accuracy_score(yt, yp))
            if len(np.unique(yt)) == 2:
                aucs.append(roc_auc_score(yt, ypr))
    else:
        n = min(len(y_true), 25000)
        sub = rng.choice(len(y_true), size=n, replace=False) if len(y_true) > n else np.arange(len(y_true))
        yt0, yp0, ypr0 = y_true[sub], y_pred[sub], y_prob[sub]
        method = f"interaction_bootstrap_{n}_rows"
        accs, f1s, baccs, aucs = [], [], [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yt, yp, ypr = yt0[idx], yp0[idx], ypr0[idx]
            accs.append(accuracy_score(yt, yp))
            f1s.append(f1_score(yt, yp, zero_division=0))
            baccs.append(balanced_accuracy_score(yt, yp))
            if len(np.unique(yt)) == 2:
                aucs.append(roc_auc_score(yt, ypr))

    return {
        "method": method,
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "balanced_accuracy_ci95": [round(float(np.percentile(baccs, 2.5)), 4), round(float(np.percentile(baccs, 97.5)), 4)],
        "roc_auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)] if aucs else None,
    }


def evaluate_predictions(
    est: Any,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.5,
    user_ids: np.ndarray | None = None,
    compute_ci: bool = False,
) -> dict[str, Any]:
    y_arr = y.to_numpy(dtype=int)
    t0 = time.perf_counter()
    y_prob = np.clip(est.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    out: dict[str, Any] = {
        "threshold": round(threshold, 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(sens), 4),
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "f1_score": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_arr, y_pred, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_arr, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_arr, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_arr, y_prob)), 4),
        "log_loss": round(float(log_loss(y_arr, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_arr, y_prob)), 4),
        "calibration_ece": round(compute_ece(y_arr, y_prob), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "inference_time_ms": round(infer_ms, 2),
    }
    if compute_ci:
        out["bootstrap_95ci"] = student_cluster_bootstrap_ci(y_arr, y_prob, user_ids, threshold=threshold)
    return out


def generate_shap_artifacts(
    tuned_estimator: Any,
    X_train_sample: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: list[str],
    baseline_shap_path: Path,
    shap_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Generate global SHAP summary, top-3 dependence plots, local examples, and baseline vs tuned comparison."""
    shap_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Unwrap calibration wrapper if present so TreeExplainer inspects underlying fitted estimator cleanly
    raw_est = getattr(tuned_estimator, "base_estimator", tuned_estimator)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_test), size=min(1000, len(X_test)), replace=False) if len(X_test) > 1000 else np.arange(len(X_test))
    sample_X = X_test.iloc[idx].reset_index(drop=True)
    sample_y = y_test.iloc[idx].reset_index(drop=True)

    if hasattr(raw_est, "named_steps"):
        scaler = raw_est.named_steps["scaler"]
        clf = raw_est.named_steps["clf"]
        expl = shap.LinearExplainer(clf, scaler.transform(X_train_sample.iloc[: min(500, len(X_train_sample))]))
        sv = expl.shap_values(scaler.transform(sample_X))
    else:
        expl = shap.TreeExplainer(raw_est)
        sv = expl.shap_values(sample_X)
        if isinstance(sv, list):
            sv = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, 1]

    mean_abs = np.abs(sv).mean(axis=0)
    tuned_imp = sorted([(c, round(float(v), 5)) for c, v in zip(feature_cols, mean_abs)], key=lambda x: x[1], reverse=True)

    # Fig 13: SHAP Summary Plot
    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, sample_X, max_display=15, show=False)
    plt.title("Tuned Model Global SHAP Summary (Held-Out Student-Wise Test, N=1,000)")
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_summary_global.png", dpi=150)
    plt.savefig(figures_dir / "13_shap_summary_plot.png", dpi=150)
    plt.close()

    # Fig 14: Top-3 SHAP Dependence Plots
    top3 = [name for name, _ in tuned_imp[:3]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, feat in zip(axes, top3):
        f_idx = feature_cols.index(feat)
        x_vals = sample_X[feat].to_numpy()
        y_sv = sv[:, f_idx]
        # Clip extreme display percentile for readable x-axis
        lo, hi = np.percentile(x_vals, 1), np.percentile(x_vals, 99)
        mask = (x_vals >= lo) & (x_vals <= hi)
        ax.scatter(x_vals[mask], y_sv[mask], s=8, alpha=0.45, c=y_sv[mask], cmap="coolwarm")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP Value")
        ax.set_title(f"Dependence: {feat}")
        ax.grid(alpha=0.2)
    fig.suptitle("SHAP Feature Dependence Plots (Top 3 Global Features)")
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_dependence_plots.png", dpi=150)
    plt.savefig(figures_dir / "14_shap_dependence_plots.png", dpi=150)
    plt.close()

    # Local explanations (1 highest-probability correct & 1 lowest-probability risk)
    probs = tuned_estimator.predict_proba(sample_X)[:, 1]
    pos_i = int(np.argmax(probs))
    neg_i = int(np.argmin(probs))
    local_cases = []
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax, ii, label in [(axes[0], pos_i, "Representative Correct Prediction"), (axes[1], neg_i, "Representative Incorrect Risk Prediction")]:
        contrib = sorted(zip(feature_cols, sv[ii].tolist(), sample_X.iloc[ii].tolist()), key=lambda t: abs(t[1]), reverse=True)[:8]
        names_l = [f"{n} ({v:.2f})" for n, _, v in contrib[::-1]]
        vals_l = [s for _, s, _ in contrib[::-1]]
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in vals_l]
        ax.barh(names_l, vals_l, color=colors)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{label}\nP(correct)={probs[ii]:.3f}, True y={int(sample_y.iloc[ii])}")
        ax.set_xlabel("SHAP Contribution")
        ax.grid(axis="x", alpha=0.25)
        local_cases.append({
            "case": label,
            "predicted_prob": round(float(probs[ii]), 4),
            "true_label": int(sample_y.iloc[ii]),
            "top_features": [
                {"feature": n, "value": round(float(v), 4), "shap_value": round(float(s), 5)}
                for n, s, v in contrib
            ],
        })
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_local_explanations.png", dpi=150)
    plt.close()

    # Baseline vs Tuned SHAP comparison
    baseline_imp = []
    if baseline_shap_path.exists():
        b_data = json.loads(baseline_shap_path.read_text(encoding="utf-8"))
        baseline_imp = b_data.get("shap_global_importance", [])

    comp_payload = {
        "tuned_global_shap_importance": tuned_imp,
        "baseline_global_shap_importance": baseline_imp,
        "local_explanations": local_cases,
    }
    (shap_dir / "shap_comparison.json").write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")
    return comp_payload


def generate_all_15_figures(
    baseline_comp: list[dict[str, Any]],
    tuned_results: dict[str, Any],
    hpo_outputs: dict[str, Any],
    threshold_analysis: dict[str, Any],
    cal_comparison: dict[str, Any],
    curve_data: dict[str, Any],
    figures_dir: Path,
) -> None:
    """Create figures 1-12 & 15 cleanly (figures 13-14 created inside generate_shap_artifacts)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    # Focus primary bar charts on Protocol B (unseen student generalization) + Protocol A side-by-side where applicable
    base_stu = {r["model"]: r for r in baseline_comp if r["protocol"] == "student"}
    base_chr = {r["model"]: r for r in baseline_comp if r["protocol"] == "chrono"}
    models = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]

    # 1. Baseline vs Tuned Multi-Metric Comparison (Protocol B best models)
    metrics_keys = [("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("f1_score", "F1-Score")]
    best_b_name = max(models, key=lambda m: base_stu[m]["roc_auc"])
    best_t_name = tuned_results["student"]["best_family"]
    b_vals = [base_stu[best_b_name][k] for k, _ in metrics_keys]
    t_vals = [tuned_results["student"]["models"][best_t_name]["test"][k] for k, _ in metrics_keys]
    x = np.arange(len(metrics_keys))
    w = 0.35
    plt.figure(figsize=(8.5, 5))
    plt.bar(x - w / 2, b_vals, width=w, label=f"Baseline ({best_b_name})", color="#64748b")
    plt.bar(x + w / 2, t_vals, width=w, label=f"Tuned ({best_t_name})", color="#2563eb")
    for i, (bv, tv) in enumerate(zip(b_vals, t_vals)):
        plt.text(i - w / 2, bv + 0.012, f"{bv:.4f}", ha="center", fontsize=8.5)
        plt.text(i + w / 2, tv + 0.012, f"{tv:.4f}", ha="center", fontsize=8.5)
    plt.xticks(x, [lbl for _, lbl in metrics_keys])
    plt.ylim(0.0, 0.95)
    plt.ylabel("Held-Out Test Score (Protocol B)")
    plt.title("Baseline vs. Tuned Best Model Comparison (Protocol B Student-Wise)")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "01_baseline_vs_tuned_comparison.png", dpi=150)
    plt.close()

    # 2-5. Metric Comparisons (Accuracy, ROC-AUC, PR-AUC, F1)
    fig_specs = [
        ("02_accuracy_comparison.png", "accuracy", "Held-Out Test Accuracy Comparison (Baseline vs Tuned)"),
        ("03_roc_auc_comparison.png", "roc_auc", "Held-Out Test ROC-AUC Comparison (Baseline vs Tuned)"),
        ("04_pr_auc_comparison.png", "pr_auc", "Held-Out Test PR-AUC Comparison (Baseline vs Tuned)"),
        ("05_f1_score_comparison.png", "f1_score", "Held-Out Test F1-Score Comparison (Baseline vs Tuned)"),
    ]
    for fname, mkey, title in fig_specs:
        xm = np.arange(len(models))
        plt.figure(figsize=(9, 5))
        bv_s = [base_stu[m][mkey] for m in models]
        tv_s = [tuned_results["student"]["models"][m]["test"][mkey] for m in models]
        tv_c = [tuned_results["chrono"]["models"][m]["test"][mkey] for m in models]
        bw = 0.25
        plt.bar(xm - bw, bv_s, width=bw, label="Baseline (Protocol B)", color="#94a3b8")
        plt.bar(xm, tv_s, width=bw, label="Tuned (Protocol B Student)", color="#2563eb")
        plt.bar(xm + bw, tv_c, width=bw, label="Tuned (Protocol A Chrono)", color="#0d9488")
        for i in range(len(models)):
            plt.text(xm[i] - bw, bv_s[i] + 0.01, f"{bv_s[i]:.3f}", ha="center", fontsize=7.5)
            plt.text(xm[i], tv_s[i] + 0.01, f"{tv_s[i]:.3f}", ha="center", fontsize=7.5)
            plt.text(xm[i] + bw, tv_c[i] + 0.01, f"{tv_c[i]:.3f}", ha="center", fontsize=7.5)
        plt.xticks(xm, models)
        plt.ylim(0.0, 0.95)
        plt.ylabel(mkey.replace("_", " ").upper())
        plt.title(title)
        plt.legend()
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / fname, dpi=150)
        plt.close()

    # 6. Hyperparameter Optimization History (Protocol B trials across all 4 families)
    plt.figure(figsize=(9, 5))
    for fam in models:
        tr = hpo_outputs["student"][fam]["trials"]
        xs = [t["trial"] for t in tr]
        ys = [t["val_roc_auc"] for t in tr]
        plt.plot(xs, ys, marker="o", label=f"{fam} (best={max(ys):.4f})")
    plt.xlabel("Randomized Search Trial #")
    plt.ylabel("Validation ROC-AUC")
    plt.title("Hyperparameter Optimization History (Protocol B Validation Split)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "06_hyperparameter_optimization_history.png", dpi=150)
    plt.close()

    # 7. Hyperparameter Importance (top parameters for best tree family)
    imp_list = hpo_outputs["student"][best_t_name].get("hyperparameter_importance", [])
    if imp_list:
        pnames = [r["parameter"] for r in imp_list[::-1]]
        pvals = [r["abs_spearman_val_auc"] for r in imp_list[::-1]]
        plt.figure(figsize=(8.5, 5))
        plt.barh(pnames, pvals, color="#7c3aed")
        plt.xlabel("|Spearman Correlation| with Validation ROC-AUC")
        plt.title(f"Hyperparameter Importance ({best_t_name}, Protocol B Search Trials)")
        plt.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / "07_hyperparameter_importance.png", dpi=150)
        plt.close()

    # 8. Validation Threshold Comparison
    rows = threshold_analysis["fine_sweep"]
    ts = [r["threshold"] for r in rows]
    plt.figure(figsize=(9, 5))
    plt.plot(ts, [r["accuracy"] for r in rows], label="Accuracy", linewidth=1.8)
    plt.plot(ts, [r["f1_score"] for r in rows], label="F1-Score", linewidth=1.8)
    plt.plot(ts, [r["balanced_accuracy"] for r in rows], label="Balanced Accuracy", linewidth=1.8)
    plt.plot(ts, [r["specificity"] for r in rows], label="Specificity (Class 0)", linestyle="--")
    plt.plot(ts, [r["recall_sensitivity"] for r in rows], label="Sensitivity / Recall (Class 1)", linestyle="--")
    sel_t = threshold_analysis["selected_threshold"]
    plt.axvline(sel_t, color="black", linestyle=":", label=f"Selected Threshold = {sel_t:.2f}")
    plt.xlabel("Classification Probability Threshold")
    plt.ylabel("Validation Score")
    plt.title("Validation Threshold Optimization Trade-offs")
    plt.legend(fontsize=8.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "08_validation_threshold_comparison.png", dpi=150)
    plt.close()

    # 9. Confusion Matrices (Tuned Protocol B)
    fig, axes = plt.subplots(1, len(models), figsize=(16, 4))
    for ax, fam in zip(axes, models):
        cm = np.array(tuned_results["student"]["models"][fam]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{fam}\n(AUC={tuned_results['student']['models'][fam]['test']['roc_auc']:.4f})")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        th = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > th else "black", fontsize=8.5)
    fig.suptitle("Tuned Models Confusion Matrices (Protocol B Held-Out Test)")
    plt.tight_layout()
    plt.savefig(figures_dir / "09_confusion_matrices.png", dpi=150)
    plt.close()

    # 10. ROC Curves & 11. PR Curves
    plt.figure(figsize=(7.5, 5.5))
    for fam in models:
        fpr, tpr, auc_v = curve_data["student"][fam]["roc"]
        plt.plot(fpr, tpr, label=f"{fam} (AUC={auc_v:.4f})", linewidth=1.8)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Tuned ROC Curves (Protocol B Held-Out Test)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "10_roc_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7.5, 5.5))
    for fam in models:
        rec, prec, pr_v = curve_data["student"][fam]["pr"]
        plt.plot(rec, prec, label=f"{fam} (PR-AUC={pr_v:.4f})", linewidth=1.8)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Tuned Precision-Recall Curves (Protocol B Held-Out Test)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "11_pr_curves.png", dpi=150)
    plt.close()

    # 12. Calibration Curves (Uncalibrated vs Platt vs Isotonic)
    plt.figure(figsize=(7.5, 5.5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    cal_m = cal_comparison["val_calibration_metrics"]
    for cname, label in [("uncalibrated", "Uncalibrated"), ("platt_sigmoid", "Platt Scaling"), ("isotonic", "Isotonic Calibration")]:
        d = cal_m[cname]
        plt.plot(d["reliability_x"], d["reliability_y"], marker="o", label=f"{label} (Brier={d['brier_score']:.4f}, ECE={d['ece']:.4f})")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Fraction Positive")
    plt.title("Probability Calibration Curves (Out-of-Sample Validation)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "12_calibration_curves.png", dpi=150)
    plt.close()

    # 15. Generalization Gap Comparison (Train Acc - Test Acc)
    xm = np.arange(len(models))
    plt.figure(figsize=(9, 5))
    bg_s = [base_stu[m]["generalization_gap_acc"] for m in models]
    tg_s = [tuned_results["student"]["models"][m]["generalization_gap_acc"] for m in models]
    tg_c = [tuned_results["chrono"]["models"][m]["generalization_gap_acc"] for m in models]
    bw = 0.25
    plt.bar(xm - bw, bg_s, width=bw, label="Baseline (Protocol B)", color="#94a3b8")
    plt.bar(xm, tg_s, width=bw, label="Tuned (Protocol B)", color="#2563eb")
    plt.bar(xm + bw, tg_c, width=bw, label="Tuned (Protocol A)", color="#f59e0b")
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(xm, models)
    plt.ylabel("Train Accuracy - Test Accuracy (lower = less overfitting)")
    plt.title("Generalization Gap Comparison (Baseline vs. Tuned)")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures_dir / "15_generalization_gap_comparison.png", dpi=150)
    plt.close()
