"""
Reproducible Master Evaluation, Statistical Testing, Confusion Matrix,
and Black-and-White Academic Publication Graph Generator for AdaptLearn EdNet-KT1 Experiments.

Uses ONLY actual saved .pkl model artifacts, held-out test parquet splits,
and verified JSON experiment logs — zero fabricated numbers or retraining.
"""
from __future__ import annotations

import json
import math
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import chi2, norm
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(r"E:\ANTIGRAVITY\Adaptive_Learning_LLMs")
EXP_DIR = ROOT / "ml_pipeline" / "experiments" / "hyperparameter_tuning"
ART_DIR = ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1"
SPLITS_DIR = ROOT / "ml_pipeline" / "data" / "splits"
OUT_DIR = ROOT / "output_results"

sys.path.insert(0, str(EXP_DIR))
from calibration_and_threshold import compute_ece  # noqa: E402
from features import TrainStatsEncoder, enrich_full_dataset_causal_features  # noqa: E402

# Professional Black-and-White Academic Print Styling
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.9,
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "hatch.linewidth": 0.7,
})

# Distinct B&W bar styles: (facecolor, edgecolor, hatch)
BW_BAR_STYLES = [
    ("#FFFFFF", "#000000", "///"),
    ("#D9D9D9", "#000000", "..."),
    ("#A6A6A6", "#000000", ""),
    ("#595959", "#000000", "\\\\\\"),
    ("#1A1A1A", "#000000", ""),
]

# Distinct B&W line styles for ROC / PR / calibration / HPO curves
BW_LINE_STYLES = {
    "dummy_baseline": {"color": "#737373", "ls": ":", "lw": 1.4, "marker": ""},
    "logistic_regression": {"color": "#525252", "ls": "-.", "lw": 1.7, "marker": "s"},
    "random_forest": {"color": "#404040", "ls": "--", "lw": 1.7, "marker": "^"},
    "xgboost": {"color": "#000000", "ls": "-", "lw": 2.1, "marker": "o"},
    "lightgbm": {"color": "#262626", "ls": (0, (5, 2, 1, 2)), "lw": 1.7, "marker": "D"},
    "tuned_xgboost_raw": {"color": "#000000", "ls": "-", "lw": 2.4, "marker": "o"},
    "tuned_xgboost_platt": {"color": "#333333", "ls": "--", "lw": 2.0, "marker": "v"},
}


def compute_cm_derived(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    total = tn + fp + fn + tp
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1_neg = (2 * npv * spec / (npv + spec)) if (npv + spec) else 0.0
    f1_macro = 0.5 * (f1 + f1_neg)
    bacc = 0.5 * (rec + spec)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "sensitivity": round(rec, 4),
        "specificity": round(spec, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "f1_score": round(f1, 4),
        "f1_macro": round(f1_macro, 4),
        "balanced_accuracy": round(bacc, 4),
        "mcc": round(mcc, 4),
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    res = np.empty(n, dtype=float)
    res[j] = t
    return res


def delong_paired_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    preds = np.vstack([p1, p2])
    pos_preds = preds[:, pos_mask]
    neg_preds = preds[:, neg_mask]

    tx = np.vstack([_compute_midrank(pos_preds[i]) for i in range(2)])
    ty = np.vstack([_compute_midrank(neg_preds[i]) for i in range(2)])
    tz = np.vstack([_compute_midrank(preds[i]) for i in range(2)])

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    aucs = (tz[:, pos_idx].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, pos_idx] - tx) / n
    v10 = 1.0 - (tz[:, neg_idx] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    s = sx / m + sy / n
    diff = float(aucs[0] - aucs[1])
    var_diff = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    if var_diff <= 1e-18:
        return {"auc_a": round(float(aucs[0]), 6), "auc_b": round(float(aucs[1]), 6), "delta_auc": round(diff, 6), "se": 0.0, "z_stat": 0.0, "p_value": 1.0, "ci95_lo": round(diff, 6), "ci95_hi": round(diff, 6)}
    se = math.sqrt(var_diff)
    z = diff / se
    p_val = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 6),
        "auc_b": round(float(aucs[1]), 6),
        "delta_auc": round(diff, 6),
        "se": round(se, 6),
        "z_stat": round(z, 4),
        "p_value": p_val,
        "ci95_lo": round(diff - 1.959964 * se, 6),
        "ci95_hi": round(diff + 1.959964 * se, 6),
    }


def mcnemar_paired_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    n_disc = b + c
    if n_disc == 0:
        return {"n_a_right_b_wrong": b, "n_a_wrong_b_right": c, "chi2_stat": 0.0, "p_value": 1.0, "acc_diff": 0.0}
    stat = ((abs(b - c) - 1.0) ** 2) / n_disc
    p_val = float(chi2.sf(stat, df=1))
    return {
        "n_a_right_b_wrong": b,
        "n_a_wrong_b_right": c,
        "chi2_stat": round(stat, 4),
        "p_value": p_val,
        "acc_diff": round((b - c) / len(y_true), 6),
    }


def save_single_cm_png(cm: list[list[int]], title: str, subtitle: str, out_path: Path) -> None:
    """Black-and-white grayscale academic confusion matrix at 300 DPI."""
    arr = np.array(cm, dtype=int)
    row_sums = arr.sum(axis=1, keepdims=True)
    pct = np.where(row_sums > 0, arr / row_sums * 100.0, 0.0)
    cell_tags = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    im = ax.imshow(pct, cmap="Greys", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized %", fontsize=9)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Incorrect (0)", "Predicted Correct (1)"], fontsize=9.5)
    ax.set_yticklabels(["Actual Incorrect (0)", "Actual Correct (1)"], fontsize=9.5)
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("Ground-Truth Class", fontsize=10, fontweight="bold")

    for i in range(2):
        for j in range(2):
            txt_col = "#FFFFFF" if pct[i, j] > 52.0 else "#000000"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]}\n{arr[i, j]:,}\n({pct[i, j]:.2f}%)",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=10.5,
                fontweight="bold",
            )

    ax.set_title(f"{title}\n{subtitle}", fontsize=10.0, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("reports", "tables", "graphs", "confusion_matrices/protocol_A", "confusion_matrices/protocol_B", "model_wise", "metadata"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    base_eval = json.loads((ART_DIR / "evaluation_metrics.json").read_text(encoding="utf-8"))
    man_chr = json.loads((ART_DIR / "training_manifest_chrono.json").read_text(encoding="utf-8"))
    man_stu = json.loads((ART_DIR / "training_manifest_student.json").read_text(encoding="utf-8"))
    res_val = json.loads((ART_DIR / "research_validation_report.json").read_text(encoding="utf-8"))
    beh_rep = json.loads((ART_DIR / "behavioral_analysis_report.json").read_text(encoding="utf-8"))
    audit_sum = json.loads((ART_DIR / "dataset_audit_summary.json").read_text(encoding="utf-8"))
    pre_sum = json.loads((ROOT / "ml_pipeline" / "data" / "processed" / "preprocessing_summary.json").read_text(encoding="utf-8"))
    exp_sum = json.loads((EXP_DIR / "results" / "experiment_summary.json").read_text(encoding="utf-8"))
    tuned_test = json.loads((EXP_DIR / "models" / "test_metrics.json").read_text(encoding="utf-8"))
    tuned_meta = json.loads((EXP_DIR / "models" / "training_metadata.json").read_text(encoding="utf-8"))
    shap_comp = json.loads((EXP_DIR / "shap" / "shap_comparison.json").read_text(encoding="utf-8"))

    # Evaluate all saved .pkl models on held-out test splits
    pkl_probs: dict[str, dict[str, np.ndarray]] = {"chrono": {}, "student": {}}
    pkl_preds: dict[str, dict[str, np.ndarray]] = {"chrono": {}, "student": {}}
    y_tests: dict[str, np.ndarray] = {}
    pkl_log_loss: dict[str, dict[str, float]] = {"chrono": {}, "student": {}}

    for proto, manifest in [("chrono", man_chr), ("student", man_stu)]:
        te_df = pd.read_parquet(SPLITS_DIR / f"{proto}_test.parquet")
        fcols = manifest["feature_columns"]
        X_te = te_df[fcols].fillna(0.0)
        y_te = te_df["is_correct"].astype(int).to_numpy()
        y_tests[proto] = y_te
        for mname, minfo in manifest["models"].items():
            bundle = joblib.load(minfo["artifact_path"])
            est = bundle["estimator"]
            pkl_preds[proto][mname] = est.predict(X_te).astype(int)
            y_prob = np.clip(est.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
            pkl_probs[proto][mname] = y_prob
            pkl_log_loss[proto][mname] = round(float(log_loss(y_te, y_prob)), 4)

    # Enrich student splits & evaluate best_tuned_ednet_model.pkl
    proc_df = pd.read_parquet(ROOT / "ml_pipeline" / "data" / "processed" / "ednet_kt1_processed.parquet")
    enriched_df = enrich_full_dataset_causal_features(proc_df, ROOT / "contents" / "questions.csv")
    key_cols = ["user_id", "question_id", "solving_id", "timestamp"]
    enriched_dedup = enriched_df.drop_duplicates(subset=key_cols, keep="last")
    stu_tr_raw = pd.read_parquet(SPLITS_DIR / "student_train.parquet", columns=key_cols).merge(enriched_dedup, on=key_cols, how="left")
    stu_te_raw = pd.read_parquet(SPLITS_DIR / "student_test.parquet", columns=key_cols).merge(enriched_dedup, on=key_cols, how="left")
    enc_stu = TrainStatsEncoder().fit(stu_tr_raw)
    stu_te_enc = enc_stu.transform(stu_te_raw)

    tuned_bundle = joblib.load(EXP_DIR / "models" / "best_tuned_ednet_model.pkl")
    t_cols = tuned_bundle["feature_columns"]
    X_stu_te_24 = stu_te_enc[t_cols].fillna(0.0)
    y_stu_te_24 = stu_te_enc["is_correct"].astype(int).to_numpy()
    raw_tuned_est = tuned_bundle["raw_estimator"]
    cal_tuned_est = tuned_bundle["estimator"]

    pkl_probs["student"]["tuned_xgboost_raw"] = np.clip(raw_tuned_est.predict_proba(X_stu_te_24)[:, 1], 1e-6, 1.0 - 1e-6)
    pkl_preds["student"]["tuned_xgboost_raw"] = (pkl_probs["student"]["tuned_xgboost_raw"] >= 0.5).astype(int)
    pkl_probs["student"]["tuned_xgboost_platt"] = np.clip(cal_tuned_est.predict_proba(X_stu_te_24)[:, 1], 1e-6, 1.0 - 1e-6)
    pkl_preds["student"]["tuned_xgboost_platt_t063"] = (pkl_probs["student"]["tuned_xgboost_platt"] >= 0.63).astype(int)
    pkl_preds["student"]["tuned_xgboost_platt_t039"] = (pkl_probs["student"]["tuned_xgboost_platt"] >= 0.39).astype(int)

    all_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []

    def _add_record(
        exp_id: str, stage: str, protocol: str, proto_label: str, model_family: str, model_display: str,
        n_features: int, n_train: int, n_val: int, n_test: int, n_test_students: int, threshold: float,
        train_acc: float | None, train_roc_auc: float | None, val_acc: float | None, val_roc_auc: float | None,
        test_dict: dict[str, Any], ll_val: float | None, hyperparams: dict[str, Any], train_sec: float | None,
        model_bytes: int | None, version: str, has_saved_pkl: bool, cm_filename: str,
    ) -> None:
        cm = test_dict["confusion_matrix"]
        tn, fp = int(cm[0][0]), int(cm[0][1])
        fn, tp = int(cm[1][0]), int(cm[1][1])
        assert tn + fp + fn + tp == n_test, f"CM sum mismatch for {exp_id}"
        derived = compute_cm_derived(tn, fp, fn, tp)
        gen_acc = round(train_acc - derived["accuracy"], 4) if train_acc is not None else None
        gen_auc = round(train_roc_auc - test_dict["roc_auc"], 4) if (train_roc_auc is not None and test_dict.get("roc_auc") is not None) else None
        ci = test_dict.get("bootstrap_95ci", {})

        all_rows.append({
            "experiment_id": exp_id, "stage": stage, "protocol": protocol, "protocol_description": proto_label,
            "model_family": model_family, "model_display": model_display, "model_version": version,
            "n_features": n_features, "n_train": n_train, "n_val": n_val, "n_test": n_test,
            "n_test_students": n_test_students, "threshold": threshold,
            **derived,
            "roc_auc": test_dict.get("roc_auc"), "pr_auc": test_dict.get("pr_auc"), "log_loss": ll_val,
            "brier_score": test_dict.get("brier_score"), "calibration_ece": test_dict.get("calibration_ece"),
            "train_accuracy": train_acc, "train_roc_auc": train_roc_auc, "val_accuracy": val_acc, "val_roc_auc": val_roc_auc,
            "generalization_gap_acc": gen_acc, "generalization_gap_auc": gen_auc,
            "roc_auc_ci95_lo": ci.get("roc_auc_ci95", [None, None])[0] if ci.get("roc_auc_ci95") else None,
            "roc_auc_ci95_hi": ci.get("roc_auc_ci95", [None, None])[1] if ci.get("roc_auc_ci95") else None,
            "train_duration_sec": train_sec, "inference_time_ms": test_dict.get("inference_time_ms"),
            "model_size_bytes": model_bytes, "has_saved_pkl": has_saved_pkl,
            "hyperparameters_json": json.dumps(hyperparams, sort_keys=True),
        })
        cm_rows.append({
            "experiment_id": exp_id, "stage": stage, "protocol": protocol, "model_family": model_family,
            "model_display": model_display, "threshold": threshold, "n_test": n_test,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "TN_pct_of_actual_neg": round(100.0 * tn / (tn + fp), 2),
            "FP_pct_of_actual_neg": round(100.0 * fp / (tn + fp), 2),
            "FN_pct_of_actual_pos": round(100.0 * fn / (fn + tp), 2),
            "TP_pct_of_actual_pos": round(100.0 * tp / (fn + tp), 2),
            "accuracy": derived["accuracy"], "precision": derived["precision"], "recall_sensitivity": derived["sensitivity"],
            "specificity": derived["specificity"], "f1_score": derived["f1_score"], "balanced_accuracy": derived["balanced_accuracy"],
            "mcc": derived["mcc"], "cm_image_path": cm_filename,
        })
        cm_sub = "protocol_A" if protocol == "Protocol_A" else "protocol_B"
        save_single_cm_png(
            cm,
            title=f"{model_display} ({proto_label})",
            subtitle=f"Threshold t={threshold:.2f} | N={n_test:,} | Acc={derived['accuracy']:.4f}, BalAcc={derived['balanced_accuracy']:.4f}, MCC={derived['mcc']:.4f}",
            out_path=OUT_DIR / "confusion_matrices" / cm_sub / cm_filename,
        )

    display_names = {
        "dummy_baseline": "Dummy Classifier (Majority)",
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
    }
    for proto_key, proto_code, proto_lbl, n_stu_te, ver in [
        ("chrono", "Protocol_A", "Protocol A (Chronological)", pre_sum["chrono_splits"]["test_students"], man_chr["model_version"]),
        ("student", "Protocol_B", "Protocol B (Student-Wise)", pre_sum["student_splits"]["test_students"], man_stu["model_version"]),
    ]:
        pdata = base_eval[proto_key]
        for fam in ["dummy_baseline", "logistic_regression", "random_forest", "xgboost", "lightgbm"]:
            m = pdata["models"][fam]
            _add_record(
                f"{proto_code.lower()}_baseline_{fam}", "Baseline (10 Causal Features)", proto_code, proto_lbl, fam,
                f"Baseline {display_names[fam]}", 10, pdata["n_train"], pdata["n_val"], pdata["n_test"], n_stu_te, 0.50,
                m["train"]["accuracy"], m["train"]["roc_auc"], m["val"]["accuracy"], m["val"]["roc_auc"],
                m["test"], pkl_log_loss[proto_key][fam], m["hyperparameters"], m["train_duration_sec"], m["model_size_bytes"],
                ver, True, f"cm_{proto_code.lower()}_baseline_{fam}.png",
            )

    for t_key, proto_code, proto_lbl, n_tr, n_va, n_te, n_stu_te in [
        ("protocol_a_raw_tuned", "Protocol_A", "Protocol A (Chronological)", pre_sum["chrono_splits"]["train"], pre_sum["chrono_splits"]["val"], pre_sum["chrono_splits"]["test"], pre_sum["chrono_splits"]["test_students"]),
        ("protocol_b_raw_tuned", "Protocol_B", "Protocol B (Student-Wise)", pre_sum["student_splits"]["train"], pre_sum["student_splits"]["val"], pre_sum["student_splits"]["test"], pre_sum["student_splits"]["test_students"]),
    ]:
        for fam in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]:
            m = tuned_test[t_key]["models"][fam]
            is_best_xgb = (proto_code == "Protocol_B" and fam == "xgboost")
            _add_record(
                f"{proto_code.lower()}_tuned_{fam}", "Tuned HPO (24 Causal Features)", proto_code, proto_lbl, fam,
                f"Tuned {display_names[fam]}", 24, n_tr, n_va, n_te, n_stu_te, 0.50,
                m["train"]["accuracy"], m["train"]["roc_auc"], m["val"]["accuracy"], m["val"]["roc_auc"],
                m["test"], m["test"]["log_loss"], m["best_params"], m["train_sec"],
                (EXP_DIR / "models" / "best_tuned_ednet_model.pkl").stat().st_size if is_best_xgb else None,
                tuned_meta["model_version"], is_best_xgb, f"cm_{proto_code.lower()}_tuned_{fam}.png",
            )

    chr_cal_t = tuned_test["protocol_a_calibrated_balanced_threshold_test"]
    _add_record(
        "protocol_a_tuned_xgboost_platt_t064", "Tuned + Platt Calibrated (24 Features)", "Protocol_A", "Protocol A (Chronological)",
        "xgboost", "Tuned XGBoost + Platt (t=0.64)", 24, pre_sum["chrono_splits"]["train"], pre_sum["chrono_splits"]["val"],
        pre_sum["chrono_splits"]["test"], pre_sum["chrono_splits"]["test_students"], 0.64,
        None, None, None, None, chr_cal_t, chr_cal_t["log_loss"],
        {**tuned_test["protocol_a_raw_tuned"]["models"]["xgboost"]["best_params"], "calibration": "platt_sigmoid", "threshold": 0.64},
        tuned_test["protocol_a_raw_tuned"]["models"]["xgboost"]["train_sec"], None, tuned_meta["model_version"], False,
        "cm_protocol_a_tuned_xgboost_platt_t064.png",
    )

    for exp_key, exp_id, disp, t_val, cm_name in [
        ("protocol_b_calibrated_balanced_threshold_test", "protocol_b_tuned_xgboost_platt_t063", "Tuned XGBoost + Platt (Bal-Opt t=0.63)", 0.63, "cm_protocol_b_tuned_xgboost_platt_t063.png"),
        ("protocol_b_calibrated_f1_threshold_test", "protocol_b_tuned_xgboost_platt_t039", "Tuned XGBoost + Platt (F1-Opt t=0.39)", 0.39, "cm_protocol_b_tuned_xgboost_platt_t039.png"),
    ]:
        stu_cal_t = tuned_test[exp_key]
        _add_record(
            exp_id, "Tuned + Platt Calibrated (24 Features)", "Protocol_B", "Protocol B (Student-Wise)",
            "xgboost", disp, 24, pre_sum["student_splits"]["train"], pre_sum["student_splits"]["val"],
            pre_sum["student_splits"]["test"], pre_sum["student_splits"]["test_students"], t_val,
            None, None, None, None, stu_cal_t, stu_cal_t["log_loss"],
            {**tuned_test["protocol_b_raw_tuned"]["models"]["xgboost"]["best_params"], "calibration": "platt_sigmoid", "threshold": t_val},
            tuned_test["protocol_b_raw_tuned"]["models"]["xgboost"]["train_sec"],
            (EXP_DIR / "models" / "best_tuned_ednet_model.pkl").stat().st_size, tuned_meta["model_version"], True, cm_name,
        )

    df_all = pd.DataFrame(all_rows)
    df_cm = pd.DataFrame(cm_rows)
    df_all.to_csv(OUT_DIR / "tables" / "All_Model_Metrics.csv", index=False)
    df_all[df_all["protocol"] == "Protocol_A"].to_csv(OUT_DIR / "tables" / "Protocol_A_Metrics.csv", index=False)
    df_all[df_all["protocol"] == "Protocol_B"].to_csv(OUT_DIR / "tables" / "Protocol_B_Metrics.csv", index=False)
    df_cm.to_csv(OUT_DIR / "tables" / "Confusion_Matrix_Values.csv", index=False)

    # ======================== B&W ACADEMIC GRAPHS (300 DPI) ========================
    gdir = OUT_DIR / "graphs"

    # Helper for separate Protocol A and Protocol B Performance Bar Charts
    def _plot_protocol_performance(proto_code: str, proto_title: str, out_file: Path) -> None:
        sub = df_all[df_all["protocol"] == proto_code]
        labels = [r["model_display"].replace("Classifier (Majority)", "Majority").replace("Tuned XGBoost + Platt ", "Tuned XGB+Platt\n") for _, r in sub.iterrows()]
        metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-Score"), ("roc_auc", "ROC-AUC")]
        fig, ax = plt.subplots(figsize=(14.5, 5.8))
        xi = np.arange(len(sub))
        w = 0.16
        for idx, (mcol, mlbl) in enumerate(metrics):
            fc, ec, hatch = BW_BAR_STYLES[idx]
            offset = (idx - 2.0) * w
            bars = ax.bar(xi + offset, sub[mcol], w, label=mlbl, facecolor=fc, edgecolor=ec, hatch=hatch, linewidth=0.8)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
        ax.set_xticks(xi)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.13)
        ax.set_ylabel("Held-Out Test Score")
        ax.set_title(f"{proto_title} — Accuracy, Precision, Recall, F1-Score, and ROC-AUC")
        ax.legend(ncol=5, fontsize=9, frameon=True, edgecolor="#000000")
        ax.grid(axis="y", linestyle=":", color="#999999", alpha=0.6)
        plt.tight_layout()
        plt.savefig(out_file, dpi=300)
        plt.close(fig)

    _plot_protocol_performance("Protocol_A", "Protocol A (Chronological Test, N=114,405)", gdir / "performance_protocol_A.png")
    _plot_protocol_performance("Protocol_B", "Protocol B (Student-Wise Test, N=114,101)", gdir / "performance_protocol_B.png")

    # Helper for separate Protocol A / B Accuracy & ROC-AUC comparisons
    def _plot_single_metric_by_protocol(mcol: str, ylabel: str, title: str, ylim: tuple[float, float], out_file: Path, baseline_line: tuple[float, str] | None = None) -> None:
        fams = ["dummy_baseline", "logistic_regression", "random_forest", "xgboost", "lightgbm"]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
        for ax, pcode, pttl in [(axes[0], "Protocol_A", "Protocol A (Chronological, N=114,405)"), (axes[1], "Protocol_B", "Protocol B (Student-Wise, N=114,101)")]:
            x = np.arange(len(fams))
            w = 0.34
            base_vals = [float(df_all[(df_all["protocol"] == pcode) & (df_all["stage"] == "Baseline (10 Causal Features)") & (df_all["model_family"] == f)][mcol].iloc[0]) for f in fams]
            tuned_vals = []
            for f in fams:
                sub_t = df_all[(df_all["protocol"] == pcode) & (df_all["stage"] == "Tuned HPO (24 Causal Features)") & (df_all["model_family"] == f)]
                tuned_vals.append(float(sub_t[mcol].iloc[0]) if not sub_t.empty else np.nan)
            b1 = ax.bar(x - w/2, base_vals, w, label="Baseline (10 Features)", facecolor="#D9D9D9", edgecolor="#000000", hatch="///", linewidth=0.9)
            b2 = ax.bar(x + w/2, tuned_vals, w, label="Tuned HPO (24 Features)", facecolor="#262626", edgecolor="#000000", linewidth=0.9)
            for grp in (b1, b2):
                for b in grp:
                    h = b.get_height()
                    if not np.isnan(h):
                        ax.text(b.get_x() + b.get_width()/2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=45)
            if baseline_line is not None:
                ax.axhline(baseline_line[0], color="#000000", linestyle="--", linewidth=1.0, label=baseline_line[1])
            ax.set_xticks(x)
            ax.set_xticklabels(["Dummy\nMajority", "Logistic\nRegression", "Random\nForest", "XGBoost", "LightGBM"], fontsize=8.5)
            ax.set_ylim(*ylim)
            ax.set_title(pttl)
            ax.grid(axis="y", linestyle=":", color="#999999", alpha=0.6)
            ax.legend(fontsize=8, frameon=True, edgecolor="#000000")
        axes[0].set_ylabel(ylabel)
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_file, dpi=300)
        plt.close(fig)

    _plot_single_metric_by_protocol("accuracy", "Held-Out Test Accuracy (t=0.50)", "Model Accuracy Comparison — Protocol A & Protocol B (Separate Splits)", (0.45, 0.80), gdir / "model_accuracy_comparison.png")
    _plot_single_metric_by_protocol("roc_auc", "Held-Out Test ROC-AUC", "Model ROC-AUC Comparison — Protocol A & Protocol B (Separate Splits)", (0.45, 0.85), gdir / "roc_auc_comparison.png", (0.50, "Random / Dummy Baseline (0.5000)"))

    # precision_recall_f1_comparison.png (B&W 2-panel)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), sharey=True)
    for ax, pcode, pttl in [(axes[0], "Protocol_A", "Protocol A (Chronological Test, N=114,405)"), (axes[1], "Protocol_B", "Protocol B (Student-Wise Test, N=114,101)")]:
        sub = df_all[df_all["protocol"] == pcode]
        labels = [r["model_display"].replace("Baseline ", "Base ").replace("Tuned ", "Tuned ") for _, r in sub.iterrows()]
        xi = np.arange(len(sub))
        bw = 0.25
        ax.bar(xi - bw, sub["precision"], bw, label="Precision", facecolor="#FFFFFF", edgecolor="#000000", hatch="///", linewidth=0.8)
        ax.bar(xi, sub["recall"], bw, label="Recall (Sensitivity)", facecolor="#A6A6A6", edgecolor="#000000", linewidth=0.8)
        ax.bar(xi + bw, sub["f1_score"], bw, label="F1-Score", facecolor="#262626", edgecolor="#000000", linewidth=0.8)
        ax.set_xticks(xi)
        ax.set_xticklabels(labels, rotation=34, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(pttl)
        ax.grid(axis="y", linestyle=":", color="#999999", alpha=0.6)
        ax.legend(fontsize=8.5, frameon=True, edgecolor="#000000")
    axes[0].set_ylabel("Held-Out Test Score")
    fig.suptitle("Precision, Recall, and F1-Score Comparison Across All Models", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(gdir / "precision_recall_f1_comparison.png", dpi=300)
    plt.close(fig)

    # ROC & PR Curves — Separate Protocol A and Protocol B PNGs + Combined 2-Panel + Individual ROC curves!
    curve_specs = [
        ("Protocol_A", "chrono", "Protocol A (Chronological Held-Out Test, N=114,405)", [
            ("dummy_baseline", "Dummy Majority Baseline"),
            ("logistic_regression", "Baseline Logistic Regression"),
            ("random_forest", "Baseline Random Forest"),
            ("xgboost", "Baseline XGBoost"),
            ("lightgbm", "Baseline LightGBM"),
        ]),
        ("Protocol_B", "student", "Protocol B (Student-Wise Held-Out Test, N=114,101)", [
            ("dummy_baseline", "Dummy Majority Baseline"),
            ("logistic_regression", "Baseline Logistic Regression"),
            ("random_forest", "Baseline Random Forest"),
            ("xgboost", "Baseline XGBoost"),
            ("lightgbm", "Baseline LightGBM"),
            ("tuned_xgboost_raw", "Tuned XGBoost (24-Feat Raw)"),
            ("tuned_xgboost_platt", "Tuned XGBoost + Platt (24-Feat)"),
        ]),
    ]

    fig_r2, axes_r2 = plt.subplots(1, 2, figsize=(13.5, 5.6))
    fig_p2, axes_p2 = plt.subplots(1, 2, figsize=(13.5, 5.6))

    for ax_i, (pcode, proto, ttl, entries) in enumerate(curve_specs):
        yt = y_tests[proto]
        prev = float(np.mean(yt))

        fig_rs, ax_rs = plt.subplots(figsize=(7.4, 5.6))
        fig_ps, ax_ps = plt.subplots(figsize=(7.4, 5.6))

        for key, lbl in entries:
            yp = pkl_probs[proto][key]
            auc_v = roc_auc_score(yt, yp)
            ap_v = average_precision_score(yt, yp)
            fpr, tpr, _ = roc_curve(yt, yp)
            prec, rec, _ = precision_recall_curve(yt, yp)
            sr = max(1, len(fpr) // 250)
            sp = max(1, len(rec) // 250)
            st = BW_LINE_STYLES[key]

            for ax_t in (axes_r2[ax_i], ax_rs):
                ax_t.plot(fpr[::sr], tpr[::sr], label=f"{lbl} (AUC={auc_v:.4f})", color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                          marker=st["marker"] if st["marker"] else None, markevery=35)
            for ax_t in (axes_p2[ax_i], ax_ps):
                ax_t.plot(rec[::sp], prec[::sp], label=f"{lbl} (AP={ap_v:.4f})", color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                          marker=st["marker"] if st["marker"] else None, markevery=35)

            # Individual ROC curve PNG per model & protocol
            if key != "tuned_xgboost_platt":
                fig_ind, ax_ind = plt.subplots(figsize=(6.2, 5.0))
                ax_ind.plot(fpr[::sr], tpr[::sr], color="#000000", linewidth=2.2, label=f"{lbl} (AUC = {auc_v:.4f})")
                ax_ind.plot([0, 1], [0, 1], color="#737373", linestyle="--", linewidth=1.1, label="Random Chance (AUC = 0.5000)")
                ax_ind.set_xlabel("False Positive Rate (1 - Specificity)")
                ax_ind.set_ylabel("True Positive Rate (Sensitivity)")
                ax_ind.set_title(f"ROC Curve: {lbl}\n{ttl}")
                ax_ind.legend(loc="lower right", fontsize=9, frameon=True, edgecolor="#000000")
                ax_ind.grid(linestyle=":", color="#999999", alpha=0.6)
                fig_ind.tight_layout()
                fig_ind.savefig(gdir / f"roc_individual_{pcode.lower()}_{key}.png", dpi=300)
                plt.close(fig_ind)

        for ax_t in (axes_r2[ax_i], ax_rs):
            ax_t.plot([0, 1], [0, 1], color="#808080", linestyle=":", linewidth=1.2, label="Random Chance (AUC=0.5000)")
            ax_t.set_title(ttl)
            ax_t.set_xlabel("False Positive Rate (1 - Specificity)")
            ax_t.set_ylabel("True Positive Rate (Sensitivity)")
            ax_t.legend(fontsize=7.8, loc="lower right", frameon=True, edgecolor="#000000")
            ax_t.grid(linestyle=":", color="#999999", alpha=0.6)

        for ax_t in (axes_p2[ax_i], ax_ps):
            ax_t.axhline(prev, color="#808080", linestyle=":", linewidth=1.2, label=f"No-Skill Prevalence ({prev:.4f})")
            ax_t.set_title(ttl)
            ax_t.set_xlabel("Recall (Sensitivity)")
            ax_t.set_ylabel("Precision (PPV)")
            ax_t.legend(fontsize=7.8, loc="lower left", frameon=True, edgecolor="#000000")
            ax_t.grid(linestyle=":", color="#999999", alpha=0.6)

        fig_rs.tight_layout()
        fig_rs.savefig(gdir / f"roc_curves_{pcode.lower()}.png", dpi=300)
        plt.close(fig_rs)

        fig_ps.tight_layout()
        fig_ps.savefig(gdir / f"precision_recall_curves_{pcode.lower()}.png", dpi=300)
        plt.close(fig_ps)

    fig_r2.suptitle("ROC Curves — Saved Model Artifacts on Held-Out Test Splits", fontsize=12.5, fontweight="bold")
    fig_r2.tight_layout()
    fig_r2.savefig(gdir / "roc_curves.png", dpi=300)
    plt.close(fig_r2)

    fig_p2.suptitle("Precision-Recall Curves — Saved Model Artifacts on Held-Out Test Splits", fontsize=12.5, fontweight="bold")
    fig_p2.tight_layout()
    fig_p2.savefig(gdir / "precision_recall_curves.png", dpi=300)
    plt.close(fig_p2)

    # protocol_comparison.png (B&W)
    def _get_m(proto: str, stage: str, fam: str, col: str) -> float:
        sub = df_all[(df_all["protocol"] == proto) & (df_all["stage"] == stage) & (df_all["model_family"] == fam)]
        return float(sub[col].iloc[0]) if not sub.empty else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3))
    comp_fams = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]
    x = np.arange(len(comp_fams))
    w = 0.34
    for ax, stage, sttl in [(axes[0], "Baseline (10 Causal Features)", "Baseline Models (10 Features)"), (axes[1], "Tuned HPO (24 Causal Features)", "Tuned Models (24 Features)")]:
        pa_auc = [_get_m("Protocol_A", stage, f, "roc_auc") for f in comp_fams]
        pb_auc = [_get_m("Protocol_B", stage, f, "roc_auc") for f in comp_fams]
        pa_bacc = [_get_m("Protocol_A", stage, f, "balanced_accuracy") for f in comp_fams]
        pb_bacc = [_get_m("Protocol_B", stage, f, "balanced_accuracy") for f in comp_fams]
        ax.bar(x - w/2, pa_auc, w, label="Protocol A ROC-AUC", facecolor="#D9D9D9", edgecolor="#000000", hatch="///", linewidth=0.9)
        ax.bar(x + w/2, pb_auc, w, label="Protocol B ROC-AUC", facecolor="#262626", edgecolor="#000000", linewidth=0.9)
        ax.plot(x - w/2, pa_bacc, "o--", color="#525252", label="Protocol A Balanced Acc")
        ax.plot(x + w/2, pb_bacc, "s-", color="#000000", label="Protocol B Balanced Acc")
        for i in range(len(comp_fams)):
            ax.text(x[i] - w/2, pa_auc[i] + 0.005, f"{pa_auc[i]:.4f}", ha="center", fontsize=8)
            ax.text(x[i] + w/2, pb_auc[i] + 0.005, f"{pb_auc[i]:.4f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["LR", "RF", "XGBoost", "LightGBM"])
        ax.set_ylim(0.52, 0.81)
        ax.set_title(sttl)
        ax.set_ylabel("Held-Out Test Score")
        ax.legend(fontsize=8, frameon=True, edgecolor="#000000")
        ax.grid(axis="y", linestyle=":", color="#999999", alpha=0.6)
    fig.suptitle("Protocol A (Chronological) vs. Protocol B (Student-Wise) Performance", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(gdir / "protocol_comparison.png", dpi=300)
    plt.close(fig)

    # feature_ablation_comparison.png (B&W)
    ab_exps = exp_sum["feature_ablation_experiments"]
    ab_names = [e["experiment"].replace("Exp_", "Exp ").replace("_", "\n") for e in ab_exps]
    ab_aucs = [e["test_roc_auc"] for e in ab_exps]
    ab_prs = [e["test_pr_auc"] for e in ab_exps]
    ab_deltas = [round(a - ab_aucs[0], 4) for a in ab_aucs]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    xi = np.arange(len(ab_exps))
    axes[0].bar(xi - 0.18, ab_aucs, 0.36, label="Test ROC-AUC", facecolor="#D9D9D9", edgecolor="#000000", hatch="///", linewidth=0.9)
    axes[0].bar(xi + 0.18, ab_prs, 0.36, label="Test PR-AUC", facecolor="#262626", edgecolor="#000000", linewidth=0.9)
    for i, (av, pv) in enumerate(zip(ab_aucs, ab_prs)):
        axes[0].text(i - 0.18, av + 0.008, f"{av:.4f}", ha="center", fontsize=8)
        axes[0].text(i + 0.18, pv + 0.008, f"{pv:.4f}", ha="center", fontsize=8)
    axes[0].set_xticks(xi)
    axes[0].set_xticklabels(ab_names, fontsize=8)
    axes[0].set_ylim(0.5, 0.92)
    axes[0].set_ylabel("Score (Fixed LightGBM Architecture)")
    axes[0].set_title("Feature Ablation Experiments A–F (Protocol B Test)")
    axes[0].legend(frameon=True, edgecolor="#000000")
    axes[0].grid(axis="y", linestyle=":", color="#999999", alpha=0.6)

    for i, d in enumerate(ab_deltas):
        fc = "#1A1A1A" if d > 0 else ("#FFFFFF" if d < 0 else "#A6A6A6")
        ht = "///" if d < 0 else ""
        axes[1].bar(i, d, 0.52, facecolor=fc, edgecolor="#000000", hatch=ht, linewidth=0.9)
        axes[1].text(i, d + (0.004 if d >= 0 else -0.009), f"{d:+.4f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].axhline(0.0, color="#000000", linewidth=0.9)
    axes[1].set_xticks(xi)
    axes[1].set_xticklabels(ab_names, fontsize=8)
    axes[1].set_ylim(-0.09, 0.12)
    axes[1].set_ylabel("Δ Test ROC-AUC vs. Exp A Baseline")
    axes[1].set_title("ROC-AUC Gain / Loss Relative to Exp A Baseline")
    axes[1].grid(axis="y", linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "feature_ablation_comparison.png", dpi=300)
    plt.close(fig)

    # hyperparameter_tuning.png (B&W)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    for fam in ["xgboost", "lightgbm", "random_forest", "logistic_regression"]:
        trs = exp_sum["hpo_summary"]["student"][fam]["trials"]
        xs = [t["trial"] for t in trs]
        ys = [t["val_roc_auc"] for t in trs]
        st = BW_LINE_STYLES[fam]
        axes[0].plot(xs, ys, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=1.7, label=f"{fam} (best={max(ys):.4f})")
    axes[0].set_xlabel("Randomized Search Trial Index")
    axes[0].set_ylabel("Protocol B Validation ROC-AUC")
    axes[0].set_title("HPO Trial Trajectory Across 4 Model Families (Validation Only)")
    axes[0].legend(fontsize=8.5, frameon=True, edgecolor="#000000")
    axes[0].grid(linestyle=":", color="#999999", alpha=0.6)

    xgb_imp = exp_sum["hpo_summary"]["student"]["xgboost"]["hyperparameter_importance"][::-1]
    axes[1].barh([r["parameter"] for r in xgb_imp], [r["abs_spearman_val_auc"] for r in xgb_imp], facecolor="#404040", edgecolor="#000000", linewidth=0.8)
    axes[1].set_xlabel("|Spearman ρ| with Validation ROC-AUC")
    axes[1].set_title("XGBoost Hyperparameter Importance (Protocol B Trials)")
    axes[1].grid(axis="x", linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "hyperparameter_tuning.png", dpi=300)
    plt.close(fig)

    # calibration_curves.png (B&W)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    axes[0].plot([0, 1], [0, 1], ":", color="#737373", label="Perfect Calibration")
    for ck, clbl, ls, mk, col in [
        ("uncalibrated", "Uncalibrated Raw Tuned XGBoost", "--", "s", "#525252"),
        ("platt_sigmoid", "Platt Sigmoid Scaling (Selected)", "-", "o", "#000000"),
        ("isotonic", "Isotonic Calibration", "-.", "^", "#737373"),
    ]:
        cd = exp_sum["calibration_metrics"][ck]
        axes[0].plot(cd["reliability_x"], cd["reliability_y"], marker=mk, linestyle=ls, linewidth=1.8, color=col,
                     label=f"{clbl}\n(Brier={cd['brier_score']:.4f}, ECE={cd['ece']:.4f})")
    axes[0].set_title("Calibration Methods (Out-of-Sample Protocol B Validation)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Empirical Positive Fraction")
    axes[0].legend(fontsize=8, frameon=True, edgecolor="#000000")
    axes[0].grid(linestyle=":", color="#999999", alpha=0.6)

    axes[1].plot([0, 1], [0, 1], ":", color="#737373", label="Perfect Calibration")
    for mkey, mlbl, ls, mk, col in [
        ("logistic_regression", "Baseline LR", "-.", "s", "#737373"),
        ("random_forest", "Baseline RF", "--", "^", "#525252"),
        ("xgboost", "Baseline XGBoost", (0, (3, 1, 1, 1)), "D", "#262626"),
        ("tuned_xgboost_raw", "Tuned XGBoost Raw", "--", "v", "#404040"),
        ("tuned_xgboost_platt", "Tuned XGBoost + Platt", "-", "o", "#000000"),
    ]:
        yp = pkl_probs["student"][mkey]
        pt, pp = calibration_curve(y_tests["student"], yp, n_bins=10, strategy="uniform")
        bs = brier_score_loss(y_tests["student"], yp)
        ece_v = compute_ece(y_tests["student"], yp)
        axes[1].plot(pp, pt, marker=mk, linestyle=ls, linewidth=1.7, color=col, label=f"{mlbl} (Brier={bs:.4f}, ECE={ece_v:.4f})")
    axes[1].set_title("Reliability Diagram on Held-Out Protocol B Test (N=114,101)")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Empirical Positive Fraction")
    axes[1].legend(fontsize=8, frameon=True, edgecolor="#000000")
    axes[1].grid(linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "calibration_curves.png", dpi=300)
    plt.close(fig)

    # feature_importance.png (B&W)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    b_feats = man_stu["feature_columns"]
    fi_dict = base_eval["student"]["feature_importances"]
    fi_mat = pd.DataFrame({fam: dict(fi_dict[fam]) for fam in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]}).loc[b_feats]
    fi_mat["mean"] = fi_mat.mean(axis=1)
    fi_mat = fi_mat.sort_values("mean", ascending=True)
    y_i = np.arange(len(fi_mat))
    h_b = 0.2
    for idx_f, (offset, fam, lbl) in enumerate([(-1.5*h_b, "logistic_regression", "LR"), (-0.5*h_b, "random_forest", "RF"), (0.5*h_b, "xgboost", "XGB"), (1.5*h_b, "lightgbm", "LGBM")]):
        fc, ec, ht = BW_BAR_STYLES[idx_f]
        axes[0].barh(y_i + offset, fi_mat[fam], h_b, label=lbl, facecolor=fc, edgecolor=ec, hatch=ht, linewidth=0.7)
    axes[0].set_yticks(y_i)
    axes[0].set_yticklabels(fi_mat.index, fontsize=8.5)
    axes[0].set_xlabel("Normalized Feature Importance / |Coef| Share")
    axes[0].set_title("Baseline 10-Feature Importance Across Models (Protocol B)")
    axes[0].legend(fontsize=8.5, frameon=True, edgecolor="#000000")
    axes[0].grid(axis="x", linestyle=":", color="#999999", alpha=0.6)

    t_imp_vals = raw_tuned_est.feature_importances_
    t_imp_pairs = sorted(zip(t_cols, t_imp_vals), key=lambda z: z[1], reverse=True)[:15][::-1]
    axes[1].barh([p[0] for p in t_imp_pairs], [p[1] for p in t_imp_pairs], facecolor="#262626", edgecolor="#000000", linewidth=0.8)
    axes[1].set_xlabel("XGBoost Split Gain Importance Share")
    axes[1].set_title("Tuned XGBoost (24-Feature) Top 15 Feature Importances")
    axes[1].grid(axis="x", linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "feature_importance.png", dpi=300)
    plt.close(fig)

    # SHAP B&W Plots on N=1,000 held-out Protocol B sample
    rng = np.random.default_rng(42)
    s_idx = rng.choice(len(X_stu_te_24), size=min(1000, len(X_stu_te_24)), replace=False)
    sample_X = X_stu_te_24.iloc[s_idx].reset_index(drop=True)
    sample_y = y_stu_te_24[s_idx]
    expl = shap.TreeExplainer(raw_tuned_est)
    sv = expl.shap_values(sample_X)
    if isinstance(sv, list):
        sv = sv[1]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv = sv[:, :, 1]

    plt.figure(figsize=(9.5, 6.5))
    shap.summary_plot(sv, sample_X, max_display=15, show=False, cmap=plt.get_cmap("Greys"))
    plt.title("SHAP Summary Beeswarm — Tuned XGBoost (Protocol B Test, N=1,000)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(gdir / "shap_summary.png", dpi=300)
    plt.close()

    mean_abs_sv = sorted(zip(t_cols, np.abs(sv).mean(axis=0).tolist()), key=lambda z: z[1], reverse=True)[:15][::-1]
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    ax.barh([p[0] for p in mean_abs_sv], [p[1] for p in mean_abs_sv], facecolor="#262626", edgecolor="#000000", linewidth=0.8)
    for i, (_, v) in enumerate(mean_abs_sv):
        ax.text(v + 0.008, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_xlabel("Mean |SHAP Value| (log-odds impact)")
    ax.set_title("SHAP Global Feature Importance Top 15 (Tuned XGBoost, Protocol B Test)")
    ax.grid(axis="x", linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "shap_global_importance.png", dpi=300)
    plt.close(fig)

    top3_feats = [p[0] for p in sorted(zip(t_cols, np.abs(sv).mean(axis=0).tolist()), key=lambda z: z[1], reverse=True)[:3]]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, feat in zip(axes, top3_feats):
        fi = t_cols.index(feat)
        xv = sample_X[feat].to_numpy()
        yv = sv[:, fi]
        lo, hi = np.percentile(xv, 1), np.percentile(xv, 99)
        m = (xv >= lo) & (xv <= hi)
        ax.scatter(xv[m], yv[m], s=10, alpha=0.55, c=yv[m], cmap="Greys", edgecolors="#262626", linewidths=0.2)
        ax.axhline(0.0, color="#000000", linestyle="--", linewidth=0.8)
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP Value (log-odds)")
        ax.set_title(f"Dependence: {feat}")
        ax.grid(linestyle=":", color="#999999", alpha=0.5)
    fig.suptitle("SHAP Feature Dependence Plots — Top 3 Global Drivers (N=1,000)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(gdir / "shap_dependence_plots.png", dpi=300)
    plt.close(fig)

    cal_probs_s = cal_tuned_est.predict_proba(sample_X)[:, 1]
    pos_i = int(np.argmax(cal_probs_s))
    neg_i = int(np.argmin(cal_probs_s))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for ax, ii, clbl in [(axes[0], pos_i, "High-Confidence Correct Prediction"), (axes[1], neg_i, "High-Confidence Incorrect Risk Prediction")]:
        contrib = sorted(zip(t_cols, sv[ii].tolist(), sample_X.iloc[ii].tolist()), key=lambda t: abs(t[1]), reverse=True)[:8]
        names_l = [f"{n} ({v:.2f})" for n, _, v in contrib[::-1]]
        vals_l = [s for _, s, _ in contrib[::-1]]
        for idx_bar, (nm, vl) in enumerate(zip(names_l, vals_l)):
            fc = "#1A1A1A" if vl >= 0 else "#FFFFFF"
            ht = "" if vl >= 0 else "///"
            ax.barh(nm, vl, facecolor=fc, edgecolor="#000000", hatch=ht, linewidth=0.8)
        ax.axvline(0.0, color="#000000", linewidth=0.9)
        ax.set_title(f"{clbl}\nCalibrated P(correct)={cal_probs_s[ii]:.4f}, True y={int(sample_y[ii])}")
        ax.set_xlabel("SHAP Contribution (solid = +, hatched = -)")
        ax.grid(axis="x", linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "shap_local_explanations.png", dpi=300)
    plt.close(fig)

    # training_vs_testing_performance.png (B&W)
    sub_tt = df_all[df_all["train_roc_auc"].notna() & (df_all["model_family"] != "dummy_baseline")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    xi = np.arange(len(sub_tt))
    lbls_tt = [f"{'A' if r['protocol']=='Protocol_A' else 'B'}: {r['model_display'].replace('Baseline ','Base ').replace('Tuned ','Tuned ')}" for _, r in sub_tt.iterrows()]
    axes[0].bar(xi - 0.18, sub_tt["train_roc_auc"], 0.36, label="Train ROC-AUC", facecolor="#D9D9D9", edgecolor="#000000", hatch="///", linewidth=0.8)
    axes[0].bar(xi + 0.18, sub_tt["roc_auc"], 0.36, label="Held-Out Test ROC-AUC", facecolor="#262626", edgecolor="#000000", linewidth=0.8)
    axes[0].set_xticks(xi)
    axes[0].set_xticklabels(lbls_tt, rotation=42, ha="right", fontsize=7.5)
    axes[0].set_ylim(0.55, 0.90)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Training vs. Held-Out Test ROC-AUC")
    axes[0].legend(frameon=True, edgecolor="#000000")
    axes[0].grid(axis="y", linestyle=":", color="#999999", alpha=0.6)

    for i, v in enumerate(sub_tt["generalization_gap_auc"]):
        fc = "#FFFFFF" if v > 0.06 else "#404040"
        ht = "///" if v > 0.06 else ""
        axes[1].bar(i, v, 0.52, facecolor=fc, edgecolor="#000000", hatch=ht, linewidth=0.8)
        axes[1].text(i, v + 0.002, f"{v:+.4f}", ha="center", fontsize=7.2, rotation=45)
    axes[1].axhline(0.0, color="#000000", linewidth=0.8)
    axes[1].set_xticks(xi)
    axes[1].set_xticklabels(lbls_tt, rotation=42, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Train ROC-AUC - Test ROC-AUC")
    axes[1].set_title("Generalization Gap (Hatched = Gap > 0.06)")
    axes[1].grid(axis="y", linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "training_vs_testing_performance.png", dpi=300)
    plt.close(fig)

    # learning_curve.png (B&W)
    lc_df = pd.DataFrame(res_val["learning_curve"])
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(lc_df["n_train"], lc_df["train_roc_auc"], marker="o", linestyle="--", linewidth=1.9, color="#525252", label="Train ROC-AUC")
    ax.plot(lc_df["n_train"], lc_df["val_roc_auc"], marker="s", linestyle="-", linewidth=2.1, color="#000000", label="Validation ROC-AUC")
    for _, r in lc_df.iterrows():
        ax.text(r["n_train"], r["val_roc_auc"] - 0.0035, f"{r['val_roc_auc']:.4f}", ha="center", fontsize=8, color="#000000")
    ax.set_xlabel("Training Sample Count (Baseline Protocol B XGBoost)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Learning Curve: Train vs. Validation ROC-AUC (10%–100% Fractions)")
    ax.legend(frameon=True, edgecolor="#000000")
    ax.grid(linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "learning_curve.png", dpi=300)
    plt.close(fig)

    # threshold_optimization.png (B&W)
    th_df = pd.DataFrame(exp_sum["threshold_optimization"]["explicit_grid"])
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(th_df["threshold"], th_df["accuracy"], marker="o", linestyle="-", color="#000000", label="Accuracy", linewidth=1.8)
    ax.plot(th_df["threshold"], th_df["f1_score"], marker="s", linestyle="--", color="#262626", label="F1-Score", linewidth=1.8)
    ax.plot(th_df["threshold"], th_df["balanced_accuracy"], marker="^", linestyle="-.", color="#404040", label="Balanced Accuracy", linewidth=1.8)
    ax.plot(th_df["threshold"], th_df["specificity"], linestyle=":", color="#525252", label="Specificity (Incorrect Class 0)", linewidth=1.6)
    ax.plot(th_df["threshold"], th_df["recall_sensitivity"], linestyle=(0, (3, 1, 1, 1)), color="#737373", label="Sensitivity / Recall (Correct Class 1)", linewidth=1.6)
    ax.axvline(0.63, color="#000000", linestyle="--", linewidth=1.4, label="Selected Balanced Threshold (t=0.63)")
    ax.axvline(0.39, color="#737373", linestyle=":", linewidth=1.4, label="F1-Optimal Threshold (t=0.39)")
    ax.set_xlabel("Decision Threshold (Platt-Calibrated Tuned XGBoost Probability)")
    ax.set_ylabel("Protocol B Validation Score")
    ax.set_title("Validation Decision Threshold Trade-Offs (Protocol B)")
    ax.legend(fontsize=8, loc="lower left", frameon=True, edgecolor="#000000")
    ax.grid(linestyle=":", color="#999999", alpha=0.6)
    plt.tight_layout()
    plt.savefig(gdir / "threshold_optimization.png", dpi=300)
    plt.close(fig)

    # evaluation_metrics_heatmap.png (B&W Greys)
    hm_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "mcc"]
    hm_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Specificity", "Bal Acc", "MCC"]
    row_labels = [f"{'A' if r['protocol']=='Protocol_A' else 'B'} | {r['model_display']}" for _, r in df_all.iterrows()]
    mat = df_all[hm_cols].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12.5, 9.2))
    im = ax.imshow(mat, cmap="Greys", aspect="auto", vmin=0.0, vmax=0.95)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Score")
    ax.set_xticks(np.arange(len(hm_labels)))
    ax.set_xticklabels(hm_labels, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color="#FFFFFF" if val > 0.52 else "#000000", fontsize=7.5)
    ax.set_title("Held-Out Test Evaluation Metrics Heatmap (All 21 EdNet-KT1 Evaluations)", pad=12)
    plt.tight_layout()
    plt.savefig(gdir / "evaluation_metrics_heatmap.png", dpi=300)
    plt.close(fig)

    # Sync updated B&W CM PNGs into model_wise/<family>/
    mw_map = {
        "logistic_regression": "logistic_regression",
        "random_forest": "random_forest",
        "xgboost": "xgboost",
        "lightgbm": "lightgbm",
        "dummy_baseline": "other_models",
    }
    for fam, folder_name in mw_map.items():
        mdir = OUT_DIR / "model_wise" / folder_name
        sub_cm = df_cm[df_cm["model_family"] == fam]
        for _, crow in sub_cm.iterrows():
            src_sub = "protocol_A" if crow["protocol"] == "Protocol_A" else "protocol_B"
            src_png = OUT_DIR / "confusion_matrices" / src_sub / crow["cm_image_path"]
            if src_png.exists():
                shutil.copy2(src_png, mdir / crow["cm_image_path"])

    repro = json.loads((OUT_DIR / "metadata" / "reproducibility_details.json").read_text(encoding="utf-8"))
    repro["bw_regeneration_utc"] = datetime.now(tz=timezone.utc).isoformat()
    repro["style"] = "Black-and-White Academic Print Styling (300 DPI)"
    repro["duration_sec"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "metadata" / "reproducibility_details.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": "BW_ACADEMIC_OUTPUTS_GENERATED",
        "duration_sec": repro["duration_sec"],
        "graphs_count": len(list(gdir.glob("*.png"))),
        "cm_count": len(df_cm),
    }, indent=2))


if __name__ == "__main__":
    main()
