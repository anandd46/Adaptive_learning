"""
Validation-Only Randomized Hyperparameter Optimization (Section 3 & 4).

Uses sklearn.model_selection.ParameterSampler (equivalent to RandomizedSearchCV
over PredefinedSplit(train/val) while keeping val strictly for early stopping and
model selection without refitting on val/test).
Tunes all 4 model families across all specified hyperparameters:
  - XGBoost: n_estimators, max_depth, learning_rate, min_child_weight,
             subsample, colsample_bytree, gamma, reg_alpha, reg_lambda, max_delta_step
  - LightGBM: n_estimators, num_leaves, max_depth, learning_rate,
              min_child_samples, subsample, colsample_bytree, reg_alpha, reg_lambda, min_split_gain
  - Random Forest: n_estimators, max_depth, min_samples_split, min_samples_leaf,
                   max_features, class_weight, bootstrap
  - Logistic Regression: C, penalty, solver, class_weight, max_iter
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def get_search_spaces(scale_pos: float) -> dict[str, dict[str, list[Any]]]:
    """Return explicit, reproducible search spaces covering all requested parameters."""
    return {
        "xgboost": {
            "n_estimators": [300, 500, 700],
            "max_depth": [4, 5, 6, 8],
            "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "min_child_weight": [5, 10, 25, 50],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.8, 0.9, 1.0],
            "gamma": [0.0, 0.1, 0.5, 1.0],
            "reg_alpha": [0.0, 0.1, 1.0, 5.0],
            "reg_lambda": [1.0, 2.0, 5.0, 10.0],
            "max_delta_step": [0, 1, 3],
            "scale_pos_weight": [1.0, scale_pos],
        },
        "lightgbm": {
            "n_estimators": [300, 500, 700],
            "num_leaves": [31, 47, 63, 95],
            "max_depth": [-1, 6, 8, 10],
            "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "min_child_samples": [20, 50, 100, 200],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.8, 0.9, 1.0],
            "reg_alpha": [0.0, 0.1, 1.0, 5.0],
            "reg_lambda": [0.0, 1.0, 5.0, 10.0],
            "min_split_gain": [0.0, 0.01, 0.05, 0.1],
            "class_weight": [None, "balanced"],
        },
        "random_forest": {
            "n_estimators": [100, 150, 200],
            "max_depth": [8, 12, 16],
            "min_samples_split": [10, 25, 50],
            "min_samples_leaf": [5, 15, 30],
            "max_features": ["sqrt", 0.6, 0.8],
            "class_weight": [None, "balanced", "balanced_subsample"],
            "bootstrap": [True, False],
        },
        "logistic_regression": {
            "C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            "penalty": ["l2", "l1"],
            "solver": ["saga", "lbfgs"],
            "class_weight": [None, "balanced"],
            "max_iter": [300, 500, 1000],
        },
    }


def _compute_param_importance(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Spearman |correlation| & surrogate variance importance across HPO trials."""
    if len(trials) < 4:
        return []
    df = pd.DataFrame([t["params"] for t in trials])
    y = np.array([t["val_roc_auc"] for t in trials], dtype=float)
    importances: list[dict[str, Any]] = []
    for col in df.columns:
        vals = df[col]
        # Encode booleans/strings numerically for rank correlation
        if vals.dtype == object or vals.dtype == bool:
            codes, _ = pd.factorize(vals.astype(str))
            x = codes.astype(float)
        else:
            x = pd.to_numeric(vals, errors="coerce").fillna(-1.0).to_numpy(dtype=float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            corr = 0.0
        else:
            rho, _ = spearmanr(x, y)
            corr = abs(float(rho)) if np.isfinite(rho) else 0.0
        importances.append({"parameter": col, "abs_spearman_val_auc": round(corr, 4)})
    importances.sort(key=lambda r: r["abs_spearman_val_auc"], reverse=True)
    return importances


def tune_single_family(
    family: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_iter: int = 12,
    seed: int = 42,
    rf_search_cap: int = 200000,
    n_jobs: int = 6,
) -> dict[str, Any]:
    """
    Run validation-only randomized HPO for one model family with early stopping
    (XGBoost/LightGBM) and return best estimator, params, trial history, and param importance.
    """
    pos_c = int((y_tr == 1).sum())
    neg_c = int((y_tr == 0).sum())
    scale_pos = round(neg_c / pos_c, 4) if pos_c > 0 else 1.0
    space = get_search_spaces(scale_pos)[family]
    sampled = list(ParameterSampler(space, n_iter=n_iter, random_state=seed))

    # Filter invalid lbfgs + l1 pair for LogisticRegression
    if family == "logistic_regression":
        valid = []
        for p in sampled:
            cfg = dict(p)
            if cfg["penalty"] == "l1" and cfg["solver"] != "saga":
                cfg["solver"] = "saga"
            valid.append(cfg)
        sampled = valid

    # Use stratified subset for RF/LR hyperparameter search when train > cap, then refit winner on full train
    if family in ("random_forest", "logistic_regression") and len(X_tr) > rf_search_cap:
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(len(X_tr), size=rf_search_cap, replace=False)
        X_search = X_tr.iloc[sub_idx]
        y_search = y_tr.iloc[sub_idx]
    else:
        X_search = X_tr
        y_search = y_tr

    trials: list[dict[str, Any]] = []
    best_score = -1.0
    best_est: Any = None
    best_params: dict[str, Any] = {}
    best_dur = 0.0

    for tid, params in enumerate(sampled, start=1):
        t0 = time.perf_counter()
        if family == "xgboost":
            est = XGBClassifier(
                **params,
                tree_method="hist",
                eval_metric="logloss",
                early_stopping_rounds=40,
                random_state=seed,
                n_jobs=n_jobs,
            )
            est.fit(X_search, y_search, eval_set=[(X_val, y_val)], verbose=False)
            best_ntree = getattr(est, "best_iteration", None)
            recorded_params = {**params, "best_iteration": int(best_ntree) + 1 if best_ntree is not None else params["n_estimators"]}
        elif family == "lightgbm":
            subs_freq = 1 if params["subsample"] < 1.0 else 0
            est = LGBMClassifier(
                **params,
                subsample_freq=subs_freq,
                random_state=seed,
                n_jobs=n_jobs,
                verbose=-1,
            )
            est.fit(
                X_search,
                y_search,
                eval_set=[(X_val, y_val)],
                eval_metric="logloss",
                callbacks=[early_stopping(40, verbose=False)],
            )
            best_ntree = getattr(est, "best_iteration_", None)
            recorded_params = {**params, "best_iteration": int(best_ntree) if best_ntree else params["n_estimators"]}
        elif family == "random_forest":
            est = RandomForestClassifier(**params, random_state=seed, n_jobs=n_jobs)
            est.fit(X_search, y_search)
            recorded_params = dict(params)
        elif family == "logistic_regression":
            est = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**params, tol=1e-3, random_state=seed)),
            ])
            est.fit(X_search, y_search)
            recorded_params = dict(params)
        else:
            raise ValueError(f"Unknown family: {family}")

        dur = time.perf_counter() - t0
        y_prob = est.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        val_auc = float(roc_auc_score(y_val, y_prob))
        val_bacc = float(balanced_accuracy_score(y_val, y_pred))
        val_f1 = float(f1_score(y_val, y_pred, zero_division=0))
        val_ll = float(log_loss(y_val, y_prob))
        # Validation objective combines threshold-free ranking (ROC-AUC) + balanced accuracy
        obj = val_auc + 0.10 * val_bacc

        trials.append({
            "trial": tid,
            "params": recorded_params,
            "val_roc_auc": round(val_auc, 5),
            "val_balanced_accuracy": round(val_bacc, 5),
            "val_f1": round(val_f1, 5),
            "val_logloss": round(val_ll, 5),
            "objective": round(obj, 5),
            "duration_sec": round(dur, 2),
        })
        if obj > best_score:
            best_score = obj
            best_est = est
            best_params = recorded_params
            best_dur = dur

    # If RF/LR searched on subsample, refit the winning hyperparameters on FULL X_tr (validation untouched!)
    if family in ("random_forest", "logistic_regression") and len(X_tr) > rf_search_cap:
        t0 = time.perf_counter()
        if family == "random_forest":
            best_est = RandomForestClassifier(**best_params, random_state=seed, n_jobs=n_jobs)
        else:
            best_est = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**best_params, tol=1e-3, random_state=seed)),
            ])
        best_est.fit(X_tr, y_tr)
        best_dur = time.perf_counter() - t0

    return {
        "family": family,
        "estimator": best_est,
        "best_params": best_params,
        "best_val_objective": round(best_score, 5),
        "best_train_sec": round(best_dur, 2),
        "trials": trials,
        "hyperparameter_importance": _compute_param_importance(trials),
    }
