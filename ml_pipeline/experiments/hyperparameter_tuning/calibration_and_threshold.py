"""
Class Imbalance Comparison, Probability Calibration & Validation Threshold Optimization
(Sections 6 & 7).

All threshold tuning and calibration wrappers (Platt Scaling / Sigmoid & Isotonic)
fit ONLY on training or designated validation calibration folds — NEVER accessing
held-out test labels.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


class PostHocCalibratedModel:
    """
    Wraps a pre-fitted binary classifier with Platt (LogisticRegression) or Isotonic calibration
    fitted strictly on validation calibration probabilities (never on test labels).
    """
    def __init__(self, base_estimator: Any, method: str = "platt") -> None:
        self.base_estimator = base_estimator
        self.method = method
        self._calibrator: Any = None

    def fit_calibrator(self, X_cal: pd.DataFrame, y_cal: np.ndarray) -> "PostHocCalibratedModel":
        raw_probs = np.clip(self.base_estimator.predict_proba(X_cal)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.method == "platt":
            logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, solver="lbfgs")
            lr.fit(logits, y_cal)
            self._calibrator = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(raw_probs, y_cal)
            self._calibrator = iso
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_probs = np.clip(self.base_estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.method == "platt":
            logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            cal_p = self._calibrator.predict_proba(logits)[:, 1]
        else:
            cal_p = self._calibrator.transform(raw_probs)
        cal_p = np.clip(cal_p, 0.0, 1.0)
        return np.column_stack([1.0 - cal_p, cal_p])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def run_class_imbalance_experiments(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int = 42,
    n_jobs: int = 6,
) -> list[dict[str, Any]]:
    """
    Compare unweighted vs. class-weighted vs. random undersampling on training split only.
    Never applies SMOTE blindly to sequential student interaction logs.
    """
    y_tr_arr = y_tr.to_numpy(dtype=int)
    y_va_arr = y_val.to_numpy(dtype=int)
    rng = np.random.default_rng(seed)

    pos_idx = np.where(y_tr_arr == 1)[0]
    neg_idx = np.where(y_tr_arr == 0)[0]
    min_cnt = min(len(pos_idx), len(neg_idx))
    us_pos = rng.choice(pos_idx, size=min_cnt, replace=False)
    us_neg = rng.choice(neg_idx, size=min_cnt, replace=False)
    us_idx = np.sort(np.concatenate([us_pos, us_neg]))

    # Simple minority random oversampling (duplication) strictly inside train split
    os_neg = rng.choice(neg_idx, size=len(pos_idx), replace=True)
    os_idx = np.sort(np.concatenate([pos_idx, os_neg]))

    configs = [
        ("Original_Unweighted", X_tr, y_tr, None),
        ("Balanced_Class_Weight", X_tr, y_tr, "balanced"),
        ("Train_Random_Undersampling", X_tr.iloc[us_idx], y_tr.iloc[us_idx], None),
        ("Train_Random_Oversampling", X_tr.iloc[os_idx], y_tr.iloc[os_idx], None),
    ]

    results = []
    for label, Xf, yf, cw in configs:
        clf = LGBMClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            num_leaves=31,
            class_weight=cw,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        clf.fit(Xf, yf)
        probs = clf.predict_proba(X_val)[:, 1]
        preds = (probs >= 0.5).astype(int)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_va_arr, preds, labels=[0, 1]).ravel()]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        results.append({
            "strategy": label,
            "train_rows": int(len(Xf)),
            "train_pos_rate": round(float(np.mean(yf)), 4),
            "val_accuracy": round(float(accuracy_score(y_va_arr, preds)), 4),
            "val_balanced_accuracy": round(float(balanced_accuracy_score(y_va_arr, preds)), 4),
            "val_specificity": round(float(spec), 4),
            "val_recall": round(float(recall_score(y_va_arr, preds, zero_division=0)), 4),
            "val_f1": round(float(f1_score(y_va_arr, preds, zero_division=0)), 4),
            "val_roc_auc": round(float(roc_auc_score(y_va_arr, probs)), 4),
            "val_pr_auc": round(float(average_precision_score(y_va_arr, probs)), 4),
            "val_brier": round(float(brier_score_loss(y_va_arr, probs)), 4),
            "val_ece": round(compute_ece(y_va_arr, probs), 4),
        })
    return results


def optimize_thresholds_on_validation(
    y_val: np.ndarray,
    val_probs: np.ndarray,
) -> dict[str, Any]:
    """
    Evaluate [0.30..0.70] grid + fine sweep [0.25..0.75 step 0.01] on validation ONLY.
    Returns full grid table and optimal thresholds per criterion (Balanced Acc, F1, Accuracy).
    """
    explicit_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    fine_grid = sorted(set([round(x, 2) for x in explicit_grid] + [round(0.25 + 0.01 * i, 2) for i in range(51)]))

    def _eval_t(t: float) -> dict[str, Any]:
        preds = (val_probs >= t).astype(int)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_val, preds, labels=[0, 1]).ravel()]
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        return {
            "threshold": t,
            "accuracy": round(float(accuracy_score(y_val, preds)), 4),
            "precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
            "recall_sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "f1_score": round(float(f1_score(y_val, preds, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_val, preds, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_val, preds)), 4),
            "youden_j": round(float(sens + spec - 1.0), 4),
        }

    explicit_rows = [_eval_t(t) for t in explicit_grid]
    fine_rows = [_eval_t(t) for t in fine_grid]

    best_f1 = max(fine_rows, key=lambda r: r["f1_score"])
    best_bacc = max(fine_rows, key=lambda r: (r["balanced_accuracy"], r["f1_macro"]))
    best_acc = max(fine_rows, key=lambda r: r["accuracy"])
    best_f1_macro = max(fine_rows, key=lambda r: r["f1_macro"])

    return {
        "explicit_grid": explicit_rows,
        "fine_sweep": fine_rows,
        "best_by_f1": best_f1,
        "best_by_balanced_accuracy": best_bacc,
        "best_by_accuracy": best_acc,
        "best_by_f1_macro": best_f1_macro,
    }


def compare_calibration_methods(
    base_estimator: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Split val deterministically 50/50 into calibration-fit (val_cal) and calibration-eval (val_check)
    so Platt & Isotonic fits are evaluated out-of-sample without touching held-out test labels!
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X_val))
    rng.shuffle(idx)
    half = len(idx) // 2
    cal_idx, eval_idx = idx[:half], idx[half:]
    X_cal, y_cal = X_val.iloc[cal_idx], y_val[cal_idx]
    X_ev, y_ev = X_val.iloc[eval_idx], y_val[eval_idx]

    raw_probs = np.clip(base_estimator.predict_proba(X_ev)[:, 1], 1e-6, 1.0 - 1e-6)
    platt_model = PostHocCalibratedModel(base_estimator, method="platt").fit_calibrator(X_cal, y_cal)
    iso_model = PostHocCalibratedModel(base_estimator, method="isotonic").fit_calibrator(X_cal, y_cal)

    platt_probs = platt_model.predict_proba(X_ev)[:, 1]
    iso_probs = iso_model.predict_proba(X_ev)[:, 1]

    out = {}
    for mname, probs in [("uncalibrated", raw_probs), ("platt_sigmoid", platt_probs), ("isotonic", iso_probs)]:
        prob_true, prob_pred = calibration_curve(y_ev, probs, n_bins=10, strategy="uniform")
        out[mname] = {
            "brier_score": round(float(brier_score_loss(y_ev, probs)), 5),
            "log_loss": round(float(log_loss(y_ev, np.clip(probs, 1e-6, 1 - 1e-6))), 5),
            "ece": round(compute_ece(y_ev, probs), 5),
            "mean_pred": round(float(np.mean(probs)), 4),
            "empirical_pos_rate": round(float(np.mean(y_ev)), 4),
            "reliability_x": [round(float(v), 4) for v in prob_pred],
            "reliability_y": [round(float(v), 4) for v in prob_true],
        }

    # Select best calibrator by lowest Brier score on val_eval (still never touching test!)
    best_cal_method = min(("uncalibrated", "platt_sigmoid", "isotonic"), key=lambda m: out[m]["brier_score"])
    # Refit chosen calibrator on full X_val for downstream test evaluation
    if best_cal_method == "platt_sigmoid":
        final_cal = PostHocCalibratedModel(base_estimator, method="platt").fit_calibrator(X_val, y_val)
    elif best_cal_method == "isotonic":
        final_cal = PostHocCalibratedModel(base_estimator, method="isotonic").fit_calibrator(X_val, y_val)
    else:
        final_cal = base_estimator

    return {
        "best_method": best_cal_method,
        "val_calibration_metrics": out,
        "calibrated_estimator": final_cal,
    }
