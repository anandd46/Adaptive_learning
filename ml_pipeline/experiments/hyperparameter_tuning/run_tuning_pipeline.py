"""
Main Orchestrator for EdNet-KT1 Advanced Hyperparameter Tuning & Optimization.

Executes inside isolated ml_pipeline/experiments/hyperparameter_tuning/:
  1. Reproduces & references baseline results (untouched in ml_pipeline/artifacts/ednet_kt1/)
  2. Runs causal feature engineering + Feature Ablation Experiments A-F
  3. Runs Validation-Only Randomized HPO across XGBoost, LightGBM, RF, LR on Protocol A & B
  4. Runs Class Imbalance experiments + Platt/Isotonic Calibration + Threshold Optimization
  5. Evaluates once on held-out Chrono & Student test splits with student-cluster bootstrap CIs
  6. Generates SHAP explanations (shap/) + all 15 publication figures (figures/)
  7. Saves versioned tuned artifacts cleanly in models/ without modifying baseline artifacts.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import balanced_accuracy_score, precision_recall_curve, roc_auc_score, roc_curve

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(EXP_DIR))

from calibration_and_threshold import (  # noqa: E402
    compare_calibration_methods,
    optimize_thresholds_on_validation,
    run_class_imbalance_experiments,
)
from evaluation_and_plots import (  # noqa: E402
    evaluate_predictions,
    generate_all_15_figures,
    generate_shap_artifacts,
)
from features import (  # noqa: E402
    EXPERIMENTS_MAP,
    TrainStatsEncoder,
    assert_no_leakage_columns,
    enrich_full_dataset_causal_features,
)
from tuning import tune_single_family  # noqa: E402


def _run_feature_ablation(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    seed: int = 42,
    n_jobs: int = 6,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Run Experiments A-F using validation ROC-AUC to select best feature set."""
    rows = []
    best_exp = "Exp_A_Baseline_10"
    best_val_auc = -1.0
    best_cols = EXPERIMENTS_MAP[best_exp]

    y_tr = tr_df["is_correct"].astype(int)
    y_va = va_df["is_correct"].astype(int)
    y_te = te_df["is_correct"].astype(int)

    for exp_name, cols in EXPERIMENTS_MAP.items():
        assert_no_leakage_columns(cols)
        X_tr = tr_df[cols].fillna(0.0)
        X_va = va_df[cols].fillna(0.0)
        X_te = te_df[cols].fillna(0.0)

        clf = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=47,
            min_child_samples=50,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="logloss", callbacks=[early_stopping(35, verbose=False)])

        va_prob = clf.predict_proba(X_va)[:, 1]
        va_auc = float(roc_auc_score(y_va, va_prob))
        va_bacc = float(balanced_accuracy_score(y_va, (va_prob >= 0.5).astype(int)))
        te_m = evaluate_predictions(clf, X_te, y_te, threshold=0.5, compute_ci=False)

        rows.append({
            "experiment": exp_name,
            "n_features": len(cols),
            "features": cols,
            "val_roc_auc": round(va_auc, 4),
            "val_balanced_accuracy": round(va_bacc, 4),
            "test_roc_auc": te_m["roc_auc"],
            "test_pr_auc": te_m["pr_auc"],
            "test_accuracy": te_m["accuracy"],
            "test_f1": te_m["f1_score"],
            "test_balanced_accuracy": te_m["balanced_accuracy"],
        })
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_exp = exp_name
            best_cols = cols

    return rows, best_exp, best_cols


def run_experiment(n_iter_gbdt: int = 12, n_iter_linear_rf: int = 8, seed: int = 42) -> dict[str, Any]:
    t_start = time.perf_counter()
    results_dir = EXP_DIR / "results"
    models_dir = EXP_DIR / "models"
    figures_dir = EXP_DIR / "figures"
    shap_dir = EXP_DIR / "shap"
    for d in (results_dir, models_dir, figures_dir, shap_dir):
        d.mkdir(parents=True, exist_ok=True)

    baseline_art_dir = PROJECT_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1"
    baseline_comp = json.loads((baseline_art_dir / "model_comparison.json").read_text(encoding="utf-8"))

    # 1. Load processed dataset & official questions metadata, enrich causal features cleanly
    proc_df = pd.read_parquet(PROJECT_ROOT / "ml_pipeline" / "data" / "processed" / "ednet_kt1_processed.parquet")
    questions_csv = PROJECT_ROOT / "contents" / "questions.csv"
    enriched_df = enrich_full_dataset_causal_features(proc_df, questions_csv)
    key_cols = ["user_id", "question_id", "solving_id", "timestamp"]
    enriched_dedup = enriched_df.drop_duplicates(subset=key_cols, keep="last")

    def _build_protocol_splits(proto: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        splits_dir = PROJECT_ROOT / "ml_pipeline" / "data" / "splits"
        dfs = []
        for part_name in ("train", "val", "test"):
            sp = pd.read_parquet(splits_dir / f"{proto}_{part_name}.parquet", columns=key_cols)
            merged = sp.merge(enriched_dedup, on=key_cols, how="left")
            dfs.append(merged)
        return dfs[0], dfs[1], dfs[2]

    chrono_raw_tr, chrono_raw_va, chrono_raw_te = _build_protocol_splits("chrono")
    stu_raw_tr, stu_raw_va, stu_raw_te = _build_protocol_splits("student")

    # Fit TrainStatsEncoder strictly on each protocol's training partition ONLY (zero val/test leakage!)
    enc_chrono = TrainStatsEncoder().fit(chrono_raw_tr)
    chrono_tr = enc_chrono.transform(chrono_raw_tr)
    chrono_va = enc_chrono.transform(chrono_raw_va)
    chrono_te = enc_chrono.transform(chrono_raw_te)

    enc_stu = TrainStatsEncoder().fit(stu_raw_tr)
    stu_tr = enc_stu.transform(stu_raw_tr)
    stu_va = enc_stu.transform(stu_raw_va)
    stu_te = enc_stu.transform(stu_raw_te)

    # 2. Section 5: Feature Engineering Ablation Experiments A-F (on Protocol B student splits)
    ablation_rows, selected_exp_name, selected_features = _run_feature_ablation(stu_tr, stu_va, stu_te, seed=seed)
    assert_no_leakage_columns(selected_features)

    # 3. Section 3 & 4: Hyperparameter Optimization on BOTH Protocol A and Protocol B
    protocols = {
        "chrono": (chrono_tr, chrono_va, chrono_te, enc_chrono),
        "student": (stu_tr, stu_va, stu_te, enc_stu),
    }
    hpo_outputs: dict[str, Any] = {}
    tuned_results: dict[str, Any] = {}
    curve_data: dict[str, Any] = {"chrono": {}, "student": {}}

    for proto, (tr_d, va_d, te_d, _) in protocols.items():
        X_tr, y_tr = tr_d[selected_features].fillna(0.0), tr_d["is_correct"].astype(int)
        X_va, y_va = va_d[selected_features].fillna(0.0), va_d["is_correct"].astype(int)
        X_te, y_te = te_d[selected_features].fillna(0.0), te_d["is_correct"].astype(int)
        u_te = te_d["user_id"].to_numpy() if proto == "student" else None

        hpo_outputs[proto] = {}
        proto_models: dict[str, Any] = {}

        for fam, ni in [("xgboost", n_iter_gbdt), ("lightgbm", n_iter_gbdt), ("random_forest", n_iter_linear_rf), ("logistic_regression", n_iter_linear_rf)]:
            t_res = tune_single_family(fam, X_tr, y_tr, X_va, y_va, n_iter=ni, seed=seed)
            hpo_outputs[proto][fam] = {
                "best_params": t_res["best_params"],
                "best_val_objective": t_res["best_val_objective"],
                "best_train_sec": t_res["best_train_sec"],
                "trials": t_res["trials"],
                "hyperparameter_importance": t_res["hyperparameter_importance"],
                "estimator": t_res["estimator"],
            }

            est = t_res["estimator"]
            # Evaluate on train sample (max 100k for speed), val, and full held-out test
            tr_idx = np.random.default_rng(seed).choice(len(X_tr), size=min(100000, len(X_tr)), replace=False)
            tr_m = evaluate_predictions(est, X_tr.iloc[tr_idx], y_tr.iloc[tr_idx], threshold=0.5, compute_ci=False)
            va_m = evaluate_predictions(est, X_va, y_va, threshold=0.5, compute_ci=False)
            te_m = evaluate_predictions(est, X_te, y_te, threshold=0.5, user_ids=u_te, compute_ci=True)

            y_prob_te = est.predict_proba(X_te)[:, 1]
            fpr, tpr, _ = roc_curve(y_te, y_prob_te)
            prec, rec, _ = precision_recall_curve(y_te, y_prob_te)
            # Downsample ROC/PR curve points to 200 points for compact JSON
            stride_r = max(1, len(fpr) // 200)
            stride_p = max(1, len(rec) // 200)
            curve_data[proto][fam] = {
                "roc": (fpr[::stride_r], tpr[::stride_r], te_m["roc_auc"]),
                "pr": (rec[::stride_p], prec[::stride_p], te_m["pr_auc"]),
            }

            proto_models[fam] = {
                "best_params": t_res["best_params"],
                "train_sec": t_res["best_train_sec"],
                "train": tr_m,
                "val": va_m,
                "test": te_m,
                "generalization_gap_acc": round(tr_m["accuracy"] - te_m["accuracy"], 4),
                "generalization_gap_auc": round(tr_m["roc_auc"] - te_m["roc_auc"], 4),
            }

        # Select protocol best model strictly via validation (ROC-AUC + 0.1 * balanced_accuracy)
        best_fam = max(
            proto_models.keys(),
            key=lambda f: (proto_models[f]["val"]["roc_auc"], proto_models[f]["val"]["balanced_accuracy"]),
        )
        tuned_results[proto] = {
            "best_family": best_fam,
            "models": proto_models,
        }

    # 4. Section 7: Class Imbalance Experiments on Protocol B selected features
    X_stu_tr = stu_tr[selected_features].fillna(0.0)
    y_stu_tr = stu_tr["is_correct"].astype(int)
    X_stu_va = stu_va[selected_features].fillna(0.0)
    y_stu_va = stu_va["is_correct"].astype(int)
    X_stu_te = stu_te[selected_features].fillna(0.0)
    y_stu_te = stu_te["is_correct"].astype(int)
    u_stu_te = stu_te["user_id"].to_numpy()

    imbalance_rows = run_class_imbalance_experiments(X_stu_tr, y_stu_tr, X_stu_va, y_stu_va, seed=seed)

    # 5. Calibration & Threshold Optimization on Best Protocol B Tuned Model (strictly on validation!)
    best_stu_fam = tuned_results["student"]["best_family"]
    best_raw_est = hpo_outputs["student"][best_stu_fam]["estimator"]

    cal_comparison = compare_calibration_methods(best_raw_est, X_stu_va, y_stu_va.to_numpy(), seed=seed)
    cal_estimator = cal_comparison["calibrated_estimator"]
    # Evaluate calibrated model probabilities on validation for threshold sweep & on held-out test once
    val_cal_probs = cal_estimator.predict_proba(X_stu_va)[:, 1]
    thresh_analysis = optimize_thresholds_on_validation(y_stu_va.to_numpy(), val_cal_probs)

    # Select threshold maximizing Balanced Accuracy & macro-F1 (strong minority + majority balance)
    # Also compute F1-optimal & Accuracy-optimal for full reporting
    selected_threshold = thresh_analysis["best_by_balanced_accuracy"]["threshold"]
    thresh_analysis["selected_threshold"] = selected_threshold

    final_cal_test_metrics = evaluate_predictions(
        cal_estimator, X_stu_te, y_stu_te, threshold=selected_threshold, user_ids=u_stu_te, compute_ci=True
    )
    final_f1_thresh_test_metrics = evaluate_predictions(
        cal_estimator, X_stu_te, y_stu_te, threshold=thresh_analysis["best_by_f1"]["threshold"], user_ids=u_stu_te, compute_ci=False
    )

    # Also apply same best calibrator + threshold logic to Protocol A best model for fair reporting
    best_chr_fam = tuned_results["chrono"]["best_family"]
    best_chr_raw = hpo_outputs["chrono"][best_chr_fam]["estimator"]
    chr_cal_comp = compare_calibration_methods(best_chr_raw, chrono_va[selected_features].fillna(0.0), chrono_va["is_correct"].to_numpy(), seed=seed)
    chr_thresh = optimize_thresholds_on_validation(chrono_va["is_correct"].to_numpy(), chr_cal_comp["calibrated_estimator"].predict_proba(chrono_va[selected_features].fillna(0.0))[:, 1])
    chr_cal_test_metrics = evaluate_predictions(
        chr_cal_comp["calibrated_estimator"],
        chrono_te[selected_features].fillna(0.0),
        chrono_te["is_correct"].astype(int),
        threshold=chr_thresh["best_by_balanced_accuracy"]["threshold"],
        compute_ci=True,
    )

    # 6. Section 10: SHAP Explainability
    shap_summary = generate_shap_artifacts(
        best_raw_est,
        X_stu_tr,
        X_stu_te,
        y_stu_te,
        selected_features,
        PROJECT_ROOT / "ml_pipeline" / "results" / "evaluation_summary_student.json",
        shap_dir,
        figures_dir,
    )

    # 7. Section 12: Generate All Remaining Publication Figures
    generate_all_15_figures(
        baseline_comp,
        tuned_results,
        hpo_outputs,
        thresh_analysis,
        cal_comparison,
        curve_data,
        figures_dir,
    )

    # 8. Section 11: Save Isolated Tuned Artifacts cleanly in ml_pipeline/experiments/hyperparameter_tuning/models/
    version = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    best_pkl_path = models_dir / "best_tuned_ednet_model.pkl"
    joblib.dump(
        {
            "estimator": cal_estimator,
            "raw_estimator": best_raw_est,
            "calibration_method": cal_comparison["best_method"],
            "model_name": best_stu_fam,
            "model_version": f"tuned_v{version}",
            "domain": "ednet_kt1_toeic_english",
            "feature_columns": selected_features,
            "train_stats_encoder": {
                "global_pass_rate": enc_stu.global_pass_rate_,
                "global_avg_rt": enc_stu.global_avg_rt_,
                "item_pass_map": enc_stu.item_pass_map_,
                "bundle_pass_map": enc_stu.bundle_pass_map_,
                "part_pass_map": enc_stu.part_pass_map_,
                "item_rt_map": enc_stu.item_rt_map_,
            },
            "selected_threshold": selected_threshold,
            "f1_optimal_threshold": thresh_analysis["best_by_f1"]["threshold"],
            "hyperparameters": hpo_outputs["student"][best_stu_fam]["best_params"],
            "test_metrics": final_cal_test_metrics,
        },
        best_pkl_path,
    )

    # Strip non-serializable estimator objects from HPO dict before saving JSON
    hpo_json_clean = {
        proto: {
            fam: {k: v for k, v in d.items() if k != "estimator"}
            for fam, d in proto_dict.items()
        }
        for proto, proto_dict in hpo_outputs.items()
    }
    total_sec = round(time.perf_counter() - t_start, 2)

    (models_dir / "best_hyperparameters.json").write_text(json.dumps(hpo_outputs["student"][best_stu_fam]["best_params"], indent=2), encoding="utf-8")
    (models_dir / "feature_schema.json").write_text(json.dumps({"experiment": selected_exp_name, "feature_columns": selected_features}, indent=2), encoding="utf-8")
    (models_dir / "preprocessing_config.json").write_text(
        json.dumps(
            {
                "train_stats_encoder": "TrainStatsEncoder fitted strictly on student_train (Laplace m_item=20, m_bundle=20, m_part=50)",
                "calibration_method": cal_comparison["best_method"],
                "selected_threshold_balanced": selected_threshold,
                "f1_optimal_threshold": thresh_analysis["best_by_f1"]["threshold"],
                "accuracy_optimal_threshold": thresh_analysis["best_by_accuracy"]["threshold"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (models_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "model_version": f"tuned_v{version}",
                "best_protocol_b_family": best_stu_fam,
                "best_protocol_a_family": best_chr_fam,
                "random_seed": seed,
                "total_duration_sec": total_sec,
                "library_versions": {
                    "python": platform.python_version(),
                    "sklearn": sklearn.__version__,
                    "xgboost": xgboost.__version__,
                    "lightgbm": lightgbm.__version__,
                    "shap": shap.__version__,
                    "scipy": scipy.__version__,
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                    "joblib": joblib.__version__,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (models_dir / "validation_metrics.json").write_text(
        json.dumps(
            {
                "protocol_a_val": {f: tuned_results["chrono"]["models"][f]["val"] for f in tuned_results["chrono"]["models"]},
                "protocol_b_val": {f: tuned_results["student"]["models"][f]["val"] for f in tuned_results["student"]["models"]},
                "calibration_comparison_val": {k: v for k, v in cal_comparison["val_calibration_metrics"].items()},
                "threshold_sweep_val": thresh_analysis["explicit_grid"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (models_dir / "test_metrics.json").write_text(
        json.dumps(
            {
                "protocol_a_raw_tuned": tuned_results["chrono"],
                "protocol_b_raw_tuned": tuned_results["student"],
                "protocol_b_calibrated_balanced_threshold_test": final_cal_test_metrics,
                "protocol_b_calibrated_f1_threshold_test": final_f1_thresh_test_metrics,
                "protocol_a_calibrated_balanced_threshold_test": chr_cal_test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (models_dir / "dataset_manifest.json").write_text(
        (PROJECT_ROOT / "ml_pipeline" / "data" / "processed" / "preprocessing_summary.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    master_summary = {
        "completed_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "total_duration_sec": total_sec,
        "selected_feature_experiment": selected_exp_name,
        "selected_features": selected_features,
        "feature_ablation_experiments": ablation_rows,
        "hpo_summary": hpo_json_clean,
        "imbalance_experiments": imbalance_rows,
        "calibration_best_method": cal_comparison["best_method"],
        "calibration_metrics": cal_comparison["val_calibration_metrics"],
        "threshold_optimization": {
            "explicit_grid": thresh_analysis["explicit_grid"],
            "best_by_balanced_accuracy": thresh_analysis["best_by_balanced_accuracy"],
            "best_by_f1": thresh_analysis["best_by_f1"],
            "best_by_accuracy": thresh_analysis["best_by_accuracy"],
            "selected_threshold": selected_threshold,
        },
        "protocol_a_best_family": best_chr_fam,
        "protocol_b_best_family": best_stu_fam,
        "protocol_b_final_calibrated_test": final_cal_test_metrics,
        "protocol_b_final_f1_threshold_test": final_f1_thresh_test_metrics,
        "protocol_a_final_calibrated_test": chr_cal_test_metrics,
        "shap_top10_global": shap_summary["tuned_global_shap_importance"][:10],
        "shap_local_explanations": shap_summary["local_explanations"],
        "best_model_artifact": str(best_pkl_path),
    }
    (results_dir / "experiment_summary.json").write_text(json.dumps(master_summary, indent=2), encoding="utf-8")
    return master_summary


if __name__ == "__main__":
    summary = run_experiment()
    print(json.dumps({
        "status": "TUNING_PIPELINE_COMPLETED",
        "duration_sec": summary["total_duration_sec"],
        "selected_feature_experiment": summary["selected_feature_experiment"],
        "protocol_a_best_family": summary["protocol_a_best_family"],
        "protocol_b_best_family": summary["protocol_b_best_family"],
        "calibration_method": summary["calibration_best_method"],
        "selected_threshold": summary["threshold_optimization"]["selected_threshold"],
        "protocol_b_final_test": summary["protocol_b_final_calibrated_test"],
        "protocol_b_f1_thresh_test": summary["protocol_b_final_f1_threshold_test"],
        "protocol_a_final_test": summary["protocol_a_final_calibrated_test"],
    }, indent=2))
