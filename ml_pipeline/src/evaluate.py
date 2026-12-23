"""
EdNet-KT1 Advanced Model Evaluation, Target-EDA Plots & SHAP Explainability.

Calculates accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC,
Brier score, calibration ECE, 95% bootstrap CIs, generalization gap, training &
inference latency, model artifact size, ROC/PR/CM/comparison/importance plots,
and global + local SHAP explanations on held-out test data.
Selects best model STRICTLY from validation scores (never tuning on test).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
sys.path.insert(0, str(SRC_DIR))
from feature_engineering import MODEL_FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc_bin = np.mean(y_true[mask])
            conf_bin = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def _bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    # Subsample up to 25,000 rows for fast O(1s) bootstrap if test set > 25k
    if n > 25000:
        sub_idx = rng.choice(n, size=25000, replace=False)
        y_true = y_true[sub_idx]
        y_pred = y_pred[sub_idx]
        y_prob = y_prob[sub_idx]
        n = 25000

    accs, f1s, aucs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_prob[idx]
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, zero_division=0))
        if len(np.unique(yt)) == 2:
            aucs.append(roc_auc_score(yt, ypr))

    out: dict[str, list[float]] = {
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }
    if aucs:
        out["roc_auc_ci95"] = [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]
    return out


def compute_metrics(est: Any, X: pd.DataFrame, y: pd.Series, compute_ci: bool = False) -> dict[str, Any]:
    y_arr = y.to_numpy()
    t0 = time.perf_counter()
    y_pred = est.predict(X)
    y_prob = est.predict_proba(X)[:, 1]
    infer_ms = (time.perf_counter() - t0) * 1000.0

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    cls_rep = classification_report(y_arr, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
    out: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1_score": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_arr, y_pred, average="macro", zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_arr, y_prob)), 4),
        "calibration_ece": round(_compute_ece(y_arr, y_prob), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "per_class": {
            "incorrect_0": cls_rep.get("0", {}),
            "correct_1": cls_rep.get("1", {}),
        },
        "inference_time_ms": round(infer_ms, 3),
    }
    try:
        out["roc_auc"] = round(float(roc_auc_score(y_arr, y_prob)), 4)
    except ValueError:
        out["roc_auc"] = None
    try:
        out["pr_auc"] = round(float(average_precision_score(y_arr, y_prob)), 4)
    except ValueError:
        out["pr_auc"] = None

    if compute_ci and len(y_arr) >= 20:
        out["bootstrap_95ci"] = _bootstrap_ci(y_arr, y_pred, y_prob)

    return out


def generate_target_eda_figures(processed_df: pd.DataFrame, figures_dir: Path) -> dict[str, str]:
    """Generate target-dependent EDA figures once verified is_correct exists."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}

    # 1. Target is_correct class balance
    counts = processed_df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Incorrect (0)", "Correct (1)"]
    vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    plt.figure(figsize=(6.5, 4.5))
    bars = plt.bar(labels, vals, color=["#dc2626", "#16a34a"], edgecolor="white")
    total = sum(vals) or 1
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + total * 0.01, f"{v:,}\n({100*v/total:.1f}%)", ha="center", va="bottom", fontsize=9)
    plt.title(f"EdNet-KT1 Verified Target Class Distribution (N={total:,})")
    plt.ylabel("Interaction Count")
    plt.ylim(0, max(vals) * 1.16)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    p = figures_dir / "target_is_correct_distribution.png"
    plt.savefig(p, dpi=150)
    plt.close()
    generated["target_is_correct_distribution"] = str(p)

    # 2. Accuracy by TOEIC Part
    if "toeic_part" in processed_df.columns and (processed_df["toeic_part"] > 0).any():
        part_stats = processed_df[processed_df["toeic_part"] > 0].groupby("toeic_part")[TARGET_COLUMN].agg(["count", "mean"]).sort_index()
        plt.figure(figsize=(7.5, 4.5))
        plt.bar([f"Part {int(p)}" for p in part_stats.index], part_stats["mean"] * 100.0, color="#0284c7", edgecolor="white")
        for i, (_, row) in enumerate(part_stats.iterrows()):
            plt.text(i, row["mean"] * 100.0 + 1.0, f"{row['mean']*100:.1f}%\n(n={int(row['count']):,})", ha="center", fontsize=8)
        plt.title("EdNet-KT1 Accuracy Across TOEIC Parts (Joined with Official questions.csv)")
        plt.ylabel("Accuracy (%)")
        plt.ylim(0, 95)
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "accuracy_by_toeic_part.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["accuracy_by_toeic_part"] = str(p)

    # 3. Historical accuracy distributions (attempts > 0) stratified by next-item target
    has_hist = processed_df[processed_df["total_attempts"] > 0]
    if len(has_hist) > 10:
        sub = has_hist.sample(n=min(100000, len(has_hist)), random_state=42)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, col, ttl in [
            (axes[0], "previous_accuracy", "Prior Cumulative Accuracy vs. Next Correctness"),
            (axes[1], "recent_accuracy", "Prior 10-Item Recent Accuracy vs. Next Correctness"),
        ]:
            ax.hist(sub[sub[TARGET_COLUMN] == 0][col], bins=25, alpha=0.55, density=True, label="Next = Incorrect (0)", color="#dc2626")
            ax.hist(sub[sub[TARGET_COLUMN] == 1][col], bins=25, alpha=0.55, density=True, label="Next = Correct (1)", color="#16a34a")
            ax.set_title(ttl)
            ax.set_xlabel(col)
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "historical_accuracy_distributions.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["historical_accuracy_distributions"] = str(p)

    # 4. Feature correlation heatmap (sampled for speed)
    corr_cols = [c for c in MODEL_FEATURE_COLUMNS if c in processed_df.columns] + [TARGET_COLUMN]
    sub_corr = processed_df[corr_cols].sample(n=min(100000, len(processed_df)), random_state=42).corr()
    plt.figure(figsize=(9.5, 7.5))
    im = plt.imshow(sub_corr.to_numpy(), cmap="coolwarm", vmin=-0.5, vmax=0.7)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Pearson Correlation")
    plt.xticks(range(len(corr_cols)), corr_cols, rotation=40, ha="right", fontsize=8.5)
    plt.yticks(range(len(corr_cols)), corr_cols, fontsize=8.5)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            plt.text(j, i, f"{sub_corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="black")
    plt.title("EdNet-KT1 Causal Feature & Target Correlation Matrix")
    plt.tight_layout()
    p = figures_dir / "feature_target_correlations.png"
    plt.savefig(p, dpi=150)
    plt.close()
    generated["feature_target_correlations"] = str(p)

    return generated


def _extract_feature_importance(est: Any, fcols: list[str]) -> list[tuple[str, float]]:
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
        s = vals.sum()
        if s > 0:
            vals = vals / s
        return sorted([(c, round(float(v), 5)) for c, v in zip(fcols, vals)], key=lambda x: x[1], reverse=True)
    if hasattr(est, "named_steps") and hasattr(est.named_steps["clf"], "coef_"):
        vals = np.abs(est.named_steps["clf"].coef_[0])
        s = vals.sum()
        if s > 0:
            vals = vals / s
        return sorted([(c, round(float(v), 5)) for c, v in zip(fcols, vals)], key=lambda x: x[1], reverse=True)
    return []


def evaluate_all_models(
    manifest_path: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
    models_dir: Path,
) -> dict[str, Any]:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    split_tag = manifest["split_tag"]
    fcols = manifest["feature_columns"]
    X_tr, y_tr = train_df[fcols].fillna(0.0), train_df[TARGET_COLUMN].astype(int)
    X_va, y_va = val_df[fcols].fillna(0.0), val_df[TARGET_COLUMN].astype(int)
    X_te, y_te = test_df[fcols].fillna(0.0), test_df[TARGET_COLUMN].astype(int)

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    eval_table: dict[str, Any] = {}
    roc_data = []
    pr_data = []
    cm_plots = []
    feat_imps: dict[str, list[tuple[str, float]]] = {}

    for name, minfo in manifest["models"].items():
        art_file = Path(minfo["artifact_path"])
        bundle = joblib.load(art_file)
        est = bundle["estimator"]

        # Evaluate on sample of train if >100k for tractable runtime while exact on val & full held-out test
        if len(X_tr) > 100000:
            tr_idx = np.random.default_rng(42).choice(len(X_tr), size=100000, replace=False)
            tr_m = compute_metrics(est, X_tr.iloc[tr_idx], y_tr.iloc[tr_idx], compute_ci=False)
        else:
            tr_m = compute_metrics(est, X_tr, y_tr, compute_ci=False)
        va_m = compute_metrics(est, X_va, y_va, compute_ci=False)
        te_m = compute_metrics(est, X_te, y_te, compute_ci=True)

        eval_table[name] = {
            "train": tr_m,
            "val": va_m,
            "test": te_m,
            "hyperparameters": minfo["hyperparameters"],
            "train_duration_sec": minfo["train_duration_sec"],
            "model_size_bytes": art_file.stat().st_size if art_file.exists() else None,
            "generalization_gap_acc": round(tr_m["accuracy"] - te_m["accuracy"], 4),
            "generalization_gap_auc": round((tr_m["roc_auc"] or 0.0) - (te_m["roc_auc"] or 0.0), 4),
        }

        if name != "dummy_baseline":
            y_prob = est.predict_proba(X_te)[:, 1]
            if te_m["roc_auc"] is not None:
                fpr, tpr, _ = roc_curve(y_te, y_prob)
                roc_data.append((name, fpr, tpr, te_m["roc_auc"]))
            if te_m["pr_auc"] is not None:
                prec, rec, _ = precision_recall_curve(y_te, y_prob)
                pr_data.append((name, rec, prec, te_m["pr_auc"]))
            cm_plots.append((name, np.array(te_m["confusion_matrix"])))
            fi = _extract_feature_importance(est, fcols)
            if fi:
                feat_imps[name] = fi

    # 1. ROC Curves
    if roc_data:
        plt.figure(figsize=(7.5, 5.5))
        for name, fpr, tpr, auc_v in roc_data:
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc_v:.4f})", linewidth=1.8)
        plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"EdNet-KT1 ROC Curves ({split_tag} held-out test, N={len(X_te):,})")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / f"roc_curves_{split_tag}.png", dpi=150)
        if split_tag == "chrono":
            plt.savefig(figures_dir / "roc_curves.png", dpi=150)
        plt.close()

    # 2. PR Curves
    if pr_data:
        plt.figure(figsize=(7.5, 5.5))
        for name, rec, prec, pr_v in pr_data:
            plt.plot(rec, prec, label=f"{name} (PR-AUC={pr_v:.4f})", linewidth=1.8)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"EdNet-KT1 Precision-Recall Curves ({split_tag} held-out test, N={len(X_te):,})")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / f"pr_curves_{split_tag}.png", dpi=150)
        if split_tag == "chrono":
            plt.savefig(figures_dir / "pr_curves.png", dpi=150)
        plt.close()

    # 3. Confusion Matrices Grid
    if cm_plots:
        n_cm = len(cm_plots)
        fig, axes = plt.subplots(1, n_cm, figsize=(4.2 * n_cm, 4.0))
        if n_cm == 1:
            axes = [axes]
        for ax, (name, cm) in zip(axes, cm_plots):
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(name)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0", "Pred 1"])
            ax.set_yticklabels(["True 0", "True 1"])
            thresh = cm.max() / 2.0
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=9)
        fig.suptitle(f"EdNet-KT1 Confusion Matrices ({split_tag} test)")
        plt.tight_layout()
        plt.savefig(figures_dir / f"confusion_matrices_{split_tag}.png", dpi=150)
        plt.close()

    # 4. Model Comparison Bar Chart
    cand_names = [n for n in eval_table.keys() if n != "dummy_baseline"]
    if cand_names:
        x = np.arange(len(cand_names))
        w = 0.25
        plt.figure(figsize=(9.5, 5))
        plt.bar(x - w, [eval_table[n]["test"]["accuracy"] for n in cand_names], width=w, label="Accuracy", color="#2563eb")
        plt.bar(x, [eval_table[n]["test"]["f1_score"] for n in cand_names], width=w, label="F1-Score", color="#0d9488")
        plt.bar(x + w, [eval_table[n]["test"]["roc_auc"] or 0.0 for n in cand_names], width=w, label="ROC-AUC", color="#7c3aed")
        plt.xticks(x, cand_names, fontsize=9)
        plt.ylim(0.0, 1.0)
        plt.ylabel("Held-Out Test Score")
        plt.title(f"EdNet-KT1 Model Comparison ({split_tag} protocol)")
        plt.legend()
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / f"model_comparison_{split_tag}.png", dpi=150)
        if split_tag == "student":
            plt.savefig(figures_dir / "model_comparison_chart.png", dpi=150)
        plt.close()

    # 5. Select best non-dummy candidate STRICTLY on VALIDATION metrics (never test)
    candidates_only = {k: v for k, v in eval_table.items() if k != "dummy_baseline"}

    def _val_rank_key(item: tuple[str, dict[str, Any]]) -> tuple[float, float, float]:
        _, m = item
        va = m["val"]
        return (
            va.get("roc_auc") or 0.0,
            va.get("f1_macro") or 0.0,
            va.get("pr_auc") or 0.0,
        )

    best_name, best_metrics = max(candidates_only.items(), key=_val_rank_key)
    best_artifact_path = manifest["models"][best_name]["artifact_path"]
    best_bundle = joblib.load(best_artifact_path)

    best_out_path = models_dir / "best_ednet_kt1_model.pkl"
    # Save best model under protocol-specific and canonical names inside isolated ml_pipeline/artifacts/ednet_kt1
    joblib.dump(
        {
            "estimator": best_bundle["estimator"],
            "model_name": best_name,
            "model_version": manifest["model_version"],
            "split_tag": split_tag,
            "domain": "ednet_kt1_toeic_english",
            "feature_columns": fcols,
            "target_column": TARGET_COLUMN,
            "hyperparameters": manifest["models"][best_name]["hyperparameters"],
            "eval_metrics": best_metrics,
        },
        best_out_path,
    )
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model_name": best_name,
                "model_version": manifest["model_version"],
                "selected_on_protocol": split_tag,
                "selection_criterion": "Highest validation (roc_auc, f1_macro, pr_auc); test never used for tuning/selection",
                "domain": "ednet_kt1_toeic_english",
                "feature_columns": fcols,
                "target_column": TARGET_COLUMN,
                "hyperparameters": manifest["models"][best_name]["hyperparameters"],
                "test_metrics": best_metrics["test"],
                "val_metrics": best_metrics["val"],
                "train_metrics": best_metrics["train"],
                "artifact_path": str(best_out_path),
            },
            f,
            indent=2,
        )

    # 6. Feature importance comparison plot for best model
    if best_name in feat_imps:
        fi_best = feat_imps[best_name]
        names_f = [k for k, _ in fi_best][::-1]
        vals_f = [v for _, v in fi_best][::-1]
        plt.figure(figsize=(8, 4.8))
        plt.barh(names_f, vals_f, color="#0284c7", edgecolor="white")
        plt.title(f"Feature Importance — Best Model: {best_name} ({split_tag})")
        plt.xlabel("Normalized Importance / |Coefficient| Share")
        plt.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / "feature_importance_comparison.png", dpi=150)
        plt.close()

    # 7. SHAP global & local explanations on best model (sampled up to 1,000 test instances)
    rng_s = np.random.default_rng(42)
    sample_idx = rng_s.choice(len(X_te), size=min(1000, len(X_te)), replace=False) if len(X_te) > 1000 else np.arange(len(X_te))
    sample_X = X_te.iloc[sample_idx].reset_index(drop=True)
    est_best = best_bundle["estimator"]
    if hasattr(est_best, "named_steps"):
        scaler = est_best.named_steps["scaler"]
        clf = est_best.named_steps["clf"]
        bg_X = scaler.transform(X_tr.iloc[: min(500, len(X_tr))])
        expl = shap.LinearExplainer(clf, bg_X)
        sv = expl.shap_values(scaler.transform(sample_X))
    else:
        expl = shap.TreeExplainer(est_best)
        sv = expl.shap_values(sample_X)
        if isinstance(sv, list):
            sv = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, 1]

    mean_abs_shap = np.abs(sv).mean(axis=0)
    shap_importance = sorted(
        [(col, round(float(val), 6)) for col, val in zip(fcols, mean_abs_shap)],
        key=lambda x: x[1],
        reverse=True,
    )

    plt.figure(figsize=(8.5, 5))
    shap.summary_plot(sv, sample_X, show=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary_global.png", dpi=150)
    plt.savefig(figures_dir / "shap_summary.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    shap.summary_plot(sv, sample_X, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_bar_importance.png", dpi=150)
    plt.close()

    # Local explanations: pick 1 highest-probability & 1 lowest-probability sample instance
    probs_s = est_best.predict_proba(sample_X)[:, 1]
    pos_idx = int(np.argmax(probs_s))
    neg_idx = int(np.argmin(probs_s))
    local_explanations = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, idx, title_tag in [(axes[0], pos_idx, "High-Confidence Correct"), (axes[1], neg_idx, "High-Confidence Incorrect Risk")]:
        contrib = sorted(zip(fcols, sv[idx].tolist(), sample_X.iloc[idx].tolist()), key=lambda t: abs(t[1]), reverse=True)
        c_names = [f"{n} ({val:.2f})" for n, _, val in contrib[::-1]]
        c_vals = [sval for _, sval, _ in contrib[::-1]]
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in c_vals]
        ax.barh(c_names, c_vals, color=colors)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{title_tag}\nP(correct)={probs_s[idx]:.3f}, True y={int(y_te.iloc[sample_idx[idx]])}")
        ax.set_xlabel("SHAP Contribution to P(correct=1)")
        ax.grid(axis="x", alpha=0.25)
        local_explanations.append({
            "case": title_tag,
            "predicted_prob_correct": round(float(probs_s[idx]), 4),
            "true_label": int(y_te.iloc[sample_idx[idx]]),
            "top_contributions": [
                {"feature": n, "value": round(float(v), 4), "shap_value": round(float(sv_i), 5)}
                for n, sv_i, v in contrib[:5]
            ],
        })
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_local_explanations.png", dpi=150)
    plt.close()

    report_payload = {
        "split_tag": split_tag,
        "best_model": best_name,
        "best_model_path": str(best_out_path),
        "model_version": manifest["model_version"],
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "n_test": int(len(X_te)),
        "models": eval_table,
        "feature_importances": feat_imps,
        "shap_global_importance": shap_importance,
        "shap_local_explanations": local_explanations,
    }
    with open(results_dir / f"evaluation_summary_{split_tag}.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained EdNet-KT1 models.")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "data" / "splits")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "results")
    parser.add_argument("--split-tag", type=str, default="chrono", choices=["chrono", "student"])
    args = parser.parse_args()

    manifest_path = args.models_dir / f"training_manifest_{args.split_tag}.json"
    if not manifest_path.exists():
        print(f"BLOCKER: Manifest {manifest_path} not found. Run train.py first.", file=sys.stderr)
        sys.exit(2)

    res = evaluate_all_models(
        manifest_path,
        pd.read_parquet(args.splits_dir / f"{args.split_tag}_train.parquet"),
        pd.read_parquet(args.splits_dir / f"{args.split_tag}_val.parquet"),
        pd.read_parquet(args.splits_dir / f"{args.split_tag}_test.parquet"),
        args.results_dir,
        args.results_dir / "figures",
        args.models_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
