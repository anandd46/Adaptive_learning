"""
EdNet-KT1 Domain-Isolated Prediction Service (Baseline + Tuned HPO Variants).

Strictly separated from AdaptLearn's Python programming curriculum models in
`backend/models/`. Supports:
  - `baseline`: `ml_pipeline/artifacts/ednet_kt1/best_ednet_kt1_model.pkl`
  - `tuned`:    `ml_pipeline/experiments/hyperparameter_tuning/models/best_tuned_ednet_model.pkl`
Preserves `baseline` as a safe fallback and never modifies Python curriculum data.
"""
from __future__ import annotations

import json
import math
import sys
import threading
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_BASELINE_DIR = _REPO_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1"
_DEFAULT_TUNED_DIR = _REPO_ROOT / "ml_pipeline" / "experiments" / "hyperparameter_tuning" / "models"
_TUNING_PKG_DIR = _REPO_ROOT / "ml_pipeline" / "experiments" / "hyperparameter_tuning"
_FORBIDDEN_INPUT_KEYS = {"user_answer", "correct_answer", "is_correct"}

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}


def _ensure_tuning_importable() -> None:
    p = str(_TUNING_PKG_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def get_ednet_model_status(
    artifact_dir: Path = _DEFAULT_BASELINE_DIR,
    tuned_dir: Path = _DEFAULT_TUNED_DIR,
) -> dict[str, Any]:
    """Return non-sensitive metadata and availability status for baseline & tuned EdNet models."""
    model_path = artifact_dir / "best_ednet_kt1_model.pkl"
    meta_path = artifact_dir / "model_metadata.json"
    tuned_pkl = tuned_dir / "best_tuned_ednet_model.pkl"
    tuned_test_json = tuned_dir / "test_metrics.json"
    tuned_preproc_json = tuned_dir / "preprocessing_config.json"
    tuned_feat_json = tuned_dir / "feature_schema.json"
    tuned_train_json = tuned_dir / "training_metadata.json"

    base_available = model_path.exists() and meta_path.exists()
    tuned_available = tuned_pkl.exists() and tuned_test_json.exists()

    out: dict[str, Any] = {
        "available": base_available,
        "tuned_available": tuned_available,
        "available_variants": [v for v, ok in [("baseline", base_available), ("tuned", tuned_available)] if ok],
        "domain": "ednet_kt1_toeic_english",
        "model_name": None,
        "model_version": None,
        "selected_on_protocol": None,
        "feature_columns": [],
        "validation_summary": {},
        "tuned_model_name": None,
        "tuned_model_version": None,
        "tuned_feature_columns": [],
        "tuned_threshold": None,
        "tuned_validation_summary": {},
    }

    if base_available:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        te = meta.get("test_metrics", {})
        out.update({
            "domain": meta.get("domain", "ednet_kt1_toeic_english"),
            "model_name": meta.get("best_model_name"),
            "model_version": meta.get("model_version"),
            "selected_on_protocol": meta.get("selected_on_protocol"),
            "feature_columns": meta.get("feature_columns", []),
            "validation_summary": {
                "accuracy": te.get("accuracy"),
                "f1_score": te.get("f1_score"),
                "roc_auc": te.get("roc_auc"),
                "pr_auc": te.get("pr_auc"),
                "calibration_ece": te.get("calibration_ece"),
            },
        })

    if tuned_available:
        t_test = json.loads(tuned_test_json.read_text(encoding="utf-8")).get("protocol_b_calibrated_balanced_threshold_test", {})
        t_prep = json.loads(tuned_preproc_json.read_text(encoding="utf-8")) if tuned_preproc_json.exists() else {}
        t_feat = json.loads(tuned_feat_json.read_text(encoding="utf-8")) if tuned_feat_json.exists() else {}
        t_meta = json.loads(tuned_train_json.read_text(encoding="utf-8")) if tuned_train_json.exists() else {}
        out.update({
            "tuned_model_name": t_meta.get("best_protocol_b_family", "xgboost"),
            "tuned_model_version": t_meta.get("model_version"),
            "tuned_feature_columns": t_feat.get("feature_columns", []),
            "tuned_threshold": t_prep.get("selected_threshold_balanced"),
            "tuned_validation_summary": {
                "accuracy": t_test.get("accuracy"),
                "balanced_accuracy": t_test.get("balanced_accuracy"),
                "f1_score": t_test.get("f1_score"),
                "roc_auc": t_test.get("roc_auc"),
                "pr_auc": t_test.get("pr_auc"),
                "calibration_ece": t_test.get("calibration_ece"),
                "brier_score": t_test.get("brier_score"),
            },
        })

    return out


def _load_bundle(
    variant: str,
    artifact_dir: Path,
    tuned_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], str, bool]:
    """Load requested variant ('baseline' or 'tuned'), falling back safely to 'baseline' if tuned is missing."""
    with _CACHE_LOCK:
        cache_key = f"{variant}::{artifact_dir}::{tuned_dir}"
        if cache_key in _CACHE:
            b, m = _CACHE[cache_key]
            return b, m, variant, False

    fallback_used = False
    actual_variant = variant
    if variant == "tuned":
        tuned_pkl = tuned_dir / "best_tuned_ednet_model.pkl"
        if tuned_pkl.exists():
            _ensure_tuning_importable()
            bundle = joblib.load(tuned_pkl)
            meta = {"calibration_method": bundle.get("calibration_method", "platt_sigmoid")}
            if artifact_dir == _DEFAULT_BASELINE_DIR and tuned_dir == _DEFAULT_TUNED_DIR:
                with _CACHE_LOCK:
                    _CACHE[cache_key] = (bundle, meta)
            return bundle, meta, "tuned", False
        actual_variant = "baseline"
        fallback_used = True

    model_path = artifact_dir / "best_ednet_kt1_model.pkl"
    meta_path = artifact_dir / "model_metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(
            "EdNet-KT1 model artifact not found. Run supervised EdNet pipeline first."
        )
    bundle = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if artifact_dir == _DEFAULT_BASELINE_DIR and tuned_dir == _DEFAULT_TUNED_DIR and not fallback_used:
        with _CACHE_LOCK:
            _CACHE[f"{actual_variant}::{artifact_dir}::{tuned_dir}"] = (bundle, meta)
    return bundle, meta, actual_variant, fallback_used


def _prepare_tuned_feature_row(payload: dict[str, Any], bundle: dict[str, Any]) -> dict[str, float]:
    """Derive exact 24 tuned features causally from payload + stored TrainStatsEncoder lookups."""
    enc = bundle.get("train_stats_encoder", {})
    g_pass = float(enc.get("global_pass_rate", 0.6526))
    g_rt = float(enc.get("global_avg_rt", 21000.0))

    elapsed_time = float(payload["elapsed_time"])
    total_attempts = float(payload["total_attempts"])
    prev_acc = float(payload["previous_accuracy"])
    rec_acc = float(payload["recent_accuracy"])
    avg_rt = float(payload["average_response_time"])
    rec_rt = float(payload["rolling_recent_response_time"])

    qid = str(payload.get("question_id") or "").strip()
    toeic_part = int(payload["toeic_part"]) if payload.get("toeic_part") is not None else 0
    bundle_size = int(payload["bundle_size"]) if payload.get("bundle_size") is not None else 1
    tag_count = int(payload["tag_count"]) if payload.get("tag_count") is not None else 0

    item_pass = float(enc.get("item_pass_map", {}).get(qid, g_pass)) if qid else g_pass
    bundle_pass = g_pass
    part_pass = float(enc.get("part_pass_map", {}).get(toeic_part, g_pass)) if toeic_part else g_pass
    item_rt = float(enc.get("item_rt_map", {}).get(qid, g_rt)) if qid else g_rt

    denom_rt = max(avg_rt, 1000.0) if total_attempts > 0 else max(elapsed_time, 1000.0)
    full_map: dict[str, float] = {
        "elapsed_time": elapsed_time,
        "log_elapsed_time": math.log1p(max(0.0, min(elapsed_time, 3_600_000.0))),
        "total_attempts": total_attempts,
        "previous_accuracy": prev_acc,
        "recent_accuracy": rec_acc,
        "accuracy_trend": rec_acc - prev_acc,
        "same_part_prior_accuracy": float(payload["same_part_prior_accuracy"]) if payload.get("same_part_prior_accuracy") is not None else prev_acc,
        "same_part_prior_attempts": float(payload["same_part_prior_attempts"]) if payload.get("same_part_prior_attempts") is not None else 0.0,
        "average_response_time": avg_rt,
        "rolling_recent_response_time": rec_rt,
        "rt_ratio": max(0.0, min(elapsed_time / denom_rt, 20.0)),
        "rt_diff_from_recent": (elapsed_time - rec_rt) if total_attempts > 0 else 0.0,
        "inter_attempt_gap_seconds": float(payload["inter_attempt_gap_seconds"]),
        "consecutive_wrong": float(payload["consecutive_wrong"]),
        "question_attempt_number": float(payload["question_attempt_number"]),
        "session_question_index": float(payload["session_question_index"]),
        "toeic_part": float(toeic_part),
        "bundle_size": float(bundle_size),
        "tag_count": float(tag_count),
        "train_question_pass_rate": float(payload.get("train_question_pass_rate") or item_pass),
        "train_bundle_pass_rate": float(payload.get("train_bundle_pass_rate") or bundle_pass),
        "train_part_pass_rate": float(payload.get("train_part_pass_rate") or part_pass),
        "train_question_avg_rt": float(payload.get("train_question_avg_rt") or item_rt),
        "rt_vs_item_avg": max(0.0, min(elapsed_time / max(item_rt, 1000.0), 20.0)),
    }
    return {col: float(full_map[col]) for col in bundle["feature_columns"]}


def predict_ednet_next_correctness(
    features: dict[str, Any],
    model_variant: str = "baseline",
    artifact_dir: Path = _DEFAULT_BASELINE_DIR,
    tuned_dir: Path = _DEFAULT_TUNED_DIR,
) -> dict[str, Any]:
    """
    Validate strictly historical features, run requested EdNet-KT1 estimator ('baseline' or 'tuned'),
    and return domain-tagged probability, thresholded class, and calibration metadata.
    """
    leaked = _FORBIDDEN_INPUT_KEYS.intersection(features.keys())
    if leaked:
        raise ValueError(f"Leakage guard triggered: forbidden keys {sorted(leaked)}")

    bundle, meta, actual_variant, fallback_used = _load_bundle(model_variant, artifact_dir, tuned_dir)
    fcols: list[str] = bundle["feature_columns"]

    if actual_variant == "tuned":
        row = _prepare_tuned_feature_row(features, bundle)
        threshold = float(bundle.get("selected_threshold", 0.5))
        cal_method = str(bundle.get("calibration_method", "platt_sigmoid"))
        ece = bundle.get("test_metrics", {}).get("calibration_ece")
    else:
        missing = [c for c in fcols if c not in features]
        if missing:
            raise ValueError(f"Missing required EdNet features: {missing}")
        row = {c: float(features[c]) for c in fcols}
        threshold = 0.5
        cal_method = "none_class_weighted"
        ece = meta.get("test_metrics", {}).get("calibration_ece")

    X = pd.DataFrame([row], columns=fcols)
    est = bundle["estimator"]
    prob_correct = float(est.predict_proba(X)[0, 1])
    pred_class = 1 if prob_correct >= threshold else 0
    confidence_margin = round(abs(prob_correct - threshold) * 2.0, 4)
    confidence_margin = min(1.0, max(0.0, confidence_margin))

    cal_note = (
        f"Platt-calibrated probability (student_test ECE={ece}, threshold={threshold})."
        if actual_variant == "tuned"
        else f"Baseline ranking probability (student_test ECE={ece}, class-weighted threshold={threshold})."
    )

    return {
        "domain": bundle.get("domain", "ednet_kt1_toeic_english"),
        "model_variant": actual_variant,
        "fallback_used": fallback_used,
        "model_name": bundle.get("model_name", "unknown"),
        "model_version": bundle.get("model_version", "unknown"),
        "predicted_class": pred_class,
        "probability_correct": round(prob_correct, 6),
        "threshold_used": threshold,
        "confidence_margin": confidence_margin,
        "calibration_method": cal_method,
        "calibration_note": cal_note,
        "disclaimer": (
            "EdNet-KT1 TOEIC English benchmark prediction — strictly isolated from "
            "AdaptLearn Python programming mastery & adaptive recommendations."
        ),
    }
