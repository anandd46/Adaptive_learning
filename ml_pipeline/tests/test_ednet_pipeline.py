"""
Automated Unit & Integration Tests for the EdNet-KT1 ML Pipeline.

All fixtures below are explicitly SYNTHETIC test fixtures designed to test
schema enforcement, leakage prevention, split invariants, unsupervised behavioral
summarization, and training/evaluation mechanics without fabricating real EdNet labels.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from behavioral_analysis import run_behavioral_analysis  # noqa: E402
from evaluate import compute_metrics, evaluate_all_models, generate_target_eda_figures  # noqa: E402
from feature_engineering import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    PROCESSED_SCHEMA_COLUMNS,
    RAW_BEHAVIORAL_FEATURE_COLUMNS,
    RAW_PROCESSED_SCHEMA_COLUMNS,
    build_raw_behavioral_rows,
    build_student_feature_rows,
)
from predict import predict_next_correctness  # noqa: E402
from preprocess import (  # noqa: E402
    MetadataBlockerError,
    chronological_split,
    load_questions_metadata,
    run_preprocessing,
    student_wise_split,
    validate_metadata,
)
from train import train_and_tune_models  # noqa: E402


def _synthetic_question_meta() -> dict[str, dict]:
    return {
        "q1": {"correct_answer": "a", "tags": "1;2", "part": 1, "bundle_id": "b1"},
        "q2": {"correct_answer": "b", "tags": "3", "part": 2, "bundle_id": "b2"},
        "q3": {"correct_answer": "c", "tags": "1", "part": 5, "bundle_id": "b3"},
    }


def test_missing_and_malformed_questions_csv_raises_blocker(tmp_path: Path):
    # 1. Nonexistent path triggers blocker
    with pytest.raises(MetadataBlockerError):
        load_questions_metadata(tmp_path / "nonexistent_questions.csv")

    # 2. CSV missing required correct_answer column triggers blocker
    bad_csv = tmp_path / "questions.csv"
    bad_csv.write_text("question_id,tags\nq1,10\n", encoding="utf-8")
    with pytest.raises(MetadataBlockerError):
        load_questions_metadata(bad_csv)

    # 3. CSV with blank/invalid answers triggers blocker
    empty_ans = tmp_path / "questions_invalid.csv"
    empty_ans.write_text("question_id,correct_answer\nq1,\n", encoding="utf-8")
    with pytest.raises(MetadataBlockerError):
        load_questions_metadata(empty_ans)


def test_metadata_validation_and_question_id_matching(tmp_path: Path):
    kt1 = tmp_path / "KT1"
    kt1.mkdir()
    with open(kt1 / "u1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "solving_id", "question_id", "user_answer", "elapsed_time"])
        w.writerow([1565096190868, 1, "q1", "a", 12000])
        w.writerow([1565096220000, 2, "q2", "b", 18000])

    # Missing metadata -> supervised_training_ready=False
    rep_missing = validate_metadata(tmp_path, kt1, questions_csv=None, artifacts_dir=tmp_path / "art")
    assert rep_missing["metadata_found"] is False
    assert rep_missing["supervised_training_ready"] is False

    # Valid metadata with matching question IDs -> supervised_training_ready=True & 100% match
    qcsv = tmp_path / "questions.csv"
    qcsv.write_text("question_id,correct_answer,tags\nq1,a,1\nq2,b,2\n", encoding="utf-8")
    rep_valid = validate_metadata(tmp_path, kt1, questions_csv=qcsv, artifacts_dir=tmp_path / "art")
    assert rep_valid["metadata_found"] is True
    assert rep_valid["schema_valid"] is True
    assert rep_valid["matched_kt1_questions"] == 2
    assert rep_valid["question_match_rate"] == 1.0
    assert rep_valid["supervised_training_ready"] is True


def test_no_supervised_artifacts_created_when_metadata_missing(tmp_path: Path):
    kt1 = tmp_path / "KT1"
    kt1.mkdir()
    (kt1 / "u1.csv").write_text("timestamp,solving_id,question_id,user_answer,elapsed_time\n1000,1,q1,a,5000\n", encoding="utf-8")
    proc_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"

    with pytest.raises(MetadataBlockerError):
        run_preprocessing(kt1, None, proc_dir, splits_dir)

    assert not proc_dir.exists()
    assert not splits_dir.exists()


def test_missing_invalid_timestamps_and_duplicate_filtering():
    meta = _synthetic_question_meta()
    raw = [
        # valid row 1 (correct)
        {"timestamp": "1000", "solving_id": "1", "question_id": "q1", "user_answer": "a", "elapsed_time": "12000"},
        # exact duplicate of row 1 -> dropped
        {"timestamp": "1000", "solving_id": "1", "question_id": "q1", "user_answer": "a", "elapsed_time": "12000"},
        # invalid timestamp (non-numeric) -> dropped
        {"timestamp": "bad_ts", "solving_id": "2", "question_id": "q2", "user_answer": "b", "elapsed_time": "10000"},
        # zero/negative timestamp -> dropped
        {"timestamp": "-10", "solving_id": "2", "question_id": "q2", "user_answer": "b", "elapsed_time": "10000"},
        # invalid answer -> dropped
        {"timestamp": "2000", "solving_id": "2", "question_id": "q2", "user_answer": "z", "elapsed_time": "10000"},
        # negative elapsed -> dropped
        {"timestamp": "3000", "solving_id": "3", "question_id": "q2", "user_answer": "b", "elapsed_time": "-500"},
        # missing question metadata -> dropped
        {"timestamp": "4000", "solving_id": "4", "question_id": "q999", "user_answer": "a", "elapsed_time": "10000"},
        # valid row 2 (incorrect)
        {"timestamp": "5000", "solving_id": "5", "question_id": "q2", "user_answer": "d", "elapsed_time": "20000"},
    ]
    proc, stats = build_student_feature_rows("u_test", raw, meta)
    assert stats["kept_rows"] == 2
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped_missing_or_invalid"] == 4
    assert stats["dropped_missing_question_meta"] == 1
    assert list(proc[0].keys()) == PROCESSED_SCHEMA_COLUMNS


def test_raw_label_free_behavioral_features_empty_and_rolling():
    # Empty rows handled cleanly
    empty_proc, empty_stats = build_raw_behavioral_rows("u_empty", [])
    assert empty_proc == []
    assert empty_stats["kept_rows"] == 0

    # Chronological sorting & label-free rolling math (never fabricates accuracy/is_correct)
    raw = [
        {"timestamp": "5000", "solving_id": "2", "question_id": "q1", "user_answer": "", "elapsed_time": "30000"},
        {"timestamp": "1000", "solving_id": "1", "question_id": "q1", "user_answer": "a", "elapsed_time": "10000"},
        {"timestamp": "1000", "solving_id": "1", "question_id": "q2", "user_answer": "b", "elapsed_time": "10000"},
    ]
    proc, stats = build_raw_behavioral_rows("u_raw", raw, recent_window=2)
    assert stats["kept_rows"] == 3
    assert list(proc[0].keys()) == RAW_PROCESSED_SCHEMA_COLUMNS
    for col in ("is_correct", "correct_answer", "previous_accuracy", "recent_accuracy", "consecutive_wrong"):
        assert col not in proc[0]

    # Row 0 (t=1000, q1)
    assert proc[0]["total_attempts"] == 0
    assert proc[0]["session_question_index"] == 1
    assert proc[0]["inter_attempt_gap_seconds"] == 0.0
    # Row 1 (t=1000, same solving_id=1 -> bundle item 2)
    assert proc[1]["total_attempts"] == 1
    assert proc[1]["session_question_index"] == 2
    assert proc[1]["average_response_time"] == 10000.0
    # Row 2 (t=5000, q1 repeated)
    assert proc[2]["total_attempts"] == 2
    assert proc[2]["question_attempt_number"] == 2
    assert proc[2]["session_question_index"] == 1
    assert proc[2]["inter_attempt_gap_seconds"] == 4.0
    assert proc[2]["rolling_recent_response_time"] == 10000.0


def test_causal_supervised_historical_features_no_leakage():
    meta = _synthetic_question_meta()
    # Deliberately unsorted input
    raw = [
        {"timestamp": "3000", "solving_id": "3", "question_id": "q1", "user_answer": "a", "elapsed_time": "15000"},
        {"timestamp": "1000", "solving_id": "1", "question_id": "q1", "user_answer": "b", "elapsed_time": "10000"},
        {"timestamp": "2000", "solving_id": "2", "question_id": "q2", "user_answer": "c", "elapsed_time": "20000"},
    ]
    proc, _ = build_student_feature_rows("u1", raw, meta, recent_window=2)
    assert proc[0]["timestamp"] == 1000 and proc[0]["is_correct"] == 0 and proc[0]["total_attempts"] == 0
    assert proc[1]["timestamp"] == 2000 and proc[1]["is_correct"] == 0 and proc[1]["consecutive_wrong"] == 1
    assert proc[2]["timestamp"] == 3000 and proc[2]["is_correct"] == 1 and proc[2]["consecutive_wrong"] == 2
    assert proc[2]["previous_accuracy"] == 0.0 and proc[2]["question_attempt_number"] == 2


def test_split_boundaries():
    df = pd.DataFrame({
        "user_id": [f"u{i // 10}" for i in range(100)],
        "solving_id": list(range(100)),
        "timestamp": list(range(1000, 1100)),
        "is_correct": [i % 2 for i in range(100)],
    })
    tr_c, va_c, te_c = chronological_split(df, 0.8, 0.1, 0.1)
    assert len(tr_c) == 80 and len(va_c) == 10 and len(te_c) == 10
    assert tr_c["timestamp"].max() < va_c["timestamp"].min() <= va_c["timestamp"].max() < te_c["timestamp"].min()

    tr_s, va_s, te_s = student_wise_split(df, 0.8, 0.1, 0.1, seed=42)
    assert set(tr_s["user_id"]).isdisjoint(set(va_s["user_id"]))
    assert set(tr_s["user_id"]).isdisjoint(set(te_s["user_id"]))
    assert set(va_s["user_id"]).isdisjoint(set(te_s["user_id"]))


def test_synthetic_fixture_train_evaluate_predict_and_leakage_guards(tmp_path: Path):
    # Explicitly SYNTHETIC fixture verifying end-to-end mechanics only
    rows = []
    for i in range(90):
        corr = 1 if i % 2 == 0 else 0
        rows.append({
            "elapsed_time": 10000 + (i % 5) * 2000,
            "total_attempts": i,
            "previous_accuracy": 0.8 if corr else 0.2,
            "recent_accuracy": 0.8 if corr else 0.2,
            "average_response_time": 15000.0,
            "consecutive_wrong": 0 if corr else 2,
            "question_attempt_number": 1,
            "rolling_recent_response_time": 14000.0,
            "inter_attempt_gap_seconds": 30.0,
            "session_question_index": 1,
            "is_correct": corr,
        })
    df = pd.DataFrame(rows)
    train_df, val_df, test_df = df.iloc[:60].copy(), df.iloc[60:75].copy(), df.iloc[75:90].copy()

    # Training rejects leaky column in feature_cols
    with pytest.raises(ValueError):
        train_and_tune_models(train_df, val_df, tmp_path / "bad", feature_cols=[*MODEL_FEATURE_COLUMNS, "user_answer"])

    models_dir = tmp_path / "artifacts"
    summary1 = train_and_tune_models(train_df, val_df, models_dir, seed=42, split_tag="chrono")
    assert {"logistic_regression", "random_forest"}.issubset(summary1.keys())

    # Evaluate on held-out synthetic test split (verifies metrics, SHAP summary, best_ednet_kt1_model.pkl)
    eval_res = evaluate_all_models(
        models_dir / "training_manifest_chrono.json",
        train_df,
        val_df,
        test_df,
        tmp_path / "results",
        tmp_path / "figures",
        models_dir,
    )
    assert Path(eval_res["best_model_path"]).exists()
    assert (tmp_path / "figures" / "roc_curves.png").exists()
    assert (tmp_path / "figures" / "pr_curves.png").exists()
    assert (tmp_path / "figures" / "shap_summary.png").exists()
    best_m = eval_res["models"][eval_res["best_model"]]["test"]
    for key in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "brier_score",
        "calibration_ece",
        "confusion_matrix",
        "inference_time_ms",
    ):
        assert key in best_m
    assert "shap_local_explanations" in eval_res
    assert len(eval_res["shap_local_explanations"]) == 2
    assert (tmp_path / "figures" / "shap_local_explanations.png").exists()

    # Verify target EDA figures helper on synthetic processed frame
    df["toeic_part"] = [1 if i % 2 == 0 else 5 for i in range(len(df))]
    t_figs = generate_target_eda_figures(df, tmp_path / "t_figs")
    assert "target_is_correct_distribution" in t_figs
    assert Path(t_figs["accuracy_by_toeic_part"]).exists()

    valid_input = {c: 0.5 for c in MODEL_FEATURE_COLUMNS}
    out1 = predict_next_correctness(valid_input, model_path=Path(eval_res["best_model_path"]))
    out2 = predict_next_correctness(valid_input, model_path=Path(eval_res["best_model_path"]))
    assert 0.0 <= out1["probability_correct"] <= 1.0
    assert out1["predicted_class"] in (0, 1)
    assert out1 == out2

    # Inference rejects prohibited keys
    with pytest.raises(ValueError):
        predict_next_correctness({**valid_input, "is_correct": 1}, model_path=Path(eval_res["best_model_path"]))
    with pytest.raises(ValueError):
        predict_next_correctness({**valid_input, "user_answer": "a"}, model_path=Path(eval_res["best_model_path"]))


def test_unsupervised_behavioral_analysis_on_empty_and_synthetic_kt1(tmp_path: Path):
    kt1 = tmp_path / "KT1"
    kt1.mkdir()
    # Create 35 synthetic student CSVs with varied interaction counts & zero/idle times + 1 empty file
    (kt1 / "u0.csv").write_text("timestamp,solving_id,question_id,user_answer,elapsed_time\n", encoding="utf-8")
    for uid in range(1, 36):
        with open(kt1 / f"u{uid}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "solving_id", "question_id", "user_answer", "elapsed_time"])
            for step in range(6 + (uid % 5)):
                w.writerow([1565000000000 + step * 30000, step + 1, f"q{(step % 4) + 1}", "a", 15000 if step > 0 else 0])

    rep = run_behavioral_analysis(
        kt1_dir=kt1,
        artifacts_dir=tmp_path / "artifacts",
        figures_dir=tmp_path / "figures",
        sample_students=36,
        min_interactions_for_clustering=5,
        seed=42,
    )
    assert rep["label_free_features_computed"] == RAW_BEHAVIORAL_FEATURE_COLUMNS
    assert rep["unsupervised_clustering"]["selected_k"] is not None
    assert "silhouette_score" in rep["unsupervised_clustering"]["candidates"][0]
    assert "accuracy" not in rep["unsupervised_clustering"]
    assert (tmp_path / "artifacts" / "behavioral_analysis_report.json").exists()
