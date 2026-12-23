"""
End-to-End Orchestrator for the EdNet-KT1 ML Pipeline.

Supports:
  --audit-only         Run full KT1 file & schema audit -> kt1_audit_summary.json
  --eda-only           Generate non-target EDA figures from audit summary
  --validate-metadata  Check for valid EdNet Contents questions.csv and item overlap
  --behavioral-only    Run label-free behavioral analysis, unsupervised K-Means
                       engagement clustering & IsolationForest anomaly detection
  (default)            Execute feasible workflow and, when verified questions.csv
                       exists, run full supervised training, Protocol A/B evaluation,
                       SHAP explanations, and research validation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SRC_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = SRC_DIR.parents[1]
sys.path.insert(0, str(SRC_DIR))

from eda_kt1 import generate_kt1_eda_figures  # noqa: E402
from inspect_dataset import run_audit  # noqa: E402
from preprocess import (  # noqa: E402
    MetadataBlockerError,
    discover_questions_csv,
    run_preprocessing,
    validate_metadata,
)


def _write_artifact_manifest(
    artifacts_dir: Path,
    audit_summary_path: Path,
    meta_report: dict[str, Any],
    supervised_outputs: dict[str, Any] | None = None,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if audit_summary_path.exists():
        audit_data = json.loads(audit_summary_path.read_text(encoding="utf-8"))
        (artifacts_dir / "dataset_audit_summary.json").write_text(
            json.dumps(audit_data, indent=2),
            encoding="utf-8",
        )
    manifest: dict[str, Any] = {
        "dataset": "EdNet-KT1",
        "domain": "TOEIC English (isolated from AdaptLearn Python programming curriculum)",
        "supervised_training_ready": bool(meta_report.get("supervised_training_ready")),
        "supervised_blocker": meta_report.get("blocker_reason"),
        "supervised_artifacts_created": bool(supervised_outputs),
        "unsupervised_behavioral_analysis": str(artifacts_dir / "behavioral_analysis_report.json"),
        "metadata_validation": str(artifacts_dir / "metadata_validation.json"),
        "dataset_audit_summary": str(artifacts_dir / "dataset_audit_summary.json"),
    }
    if supervised_outputs:
        manifest.update(supervised_outputs)
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feasible EdNet-KT1 audit, EDA, behavioral & supervised ML workflows.")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--kt1-dir", type=Path, default=None, help="Path to EdNet-KT1 CSV folder (default: <project-root>/KT1)")
    parser.add_argument("--questions-csv", type=Path, default=None, help="Path to verified EdNet Contents questions.csv")
    parser.add_argument("--max-students", type=int, default=10000, help="Deterministic sample size for supervised runs (default: 10000)")
    parser.add_argument("--sample-students", type=int, default=10000, help="Deterministic sample size for label-free behavioral analysis")
    parser.add_argument("--audit-only", action="store_true", help="Run dataset inspection/audit only")
    parser.add_argument("--eda-only", action="store_true", help="Generate non-target EDA figures only")
    parser.add_argument("--validate-metadata", action="store_true", help="Validate EdNet Contents questions.csv availability and overlap")
    parser.add_argument("--behavioral-only", action="store_true", help="Run label-free behavioral analysis and unsupervised clustering only")
    parser.add_argument("--skip-audit", action="store_true", help="Reuse existing kt1_audit_summary.json")
    parser.add_argument("--skip-behavioral", action="store_true", help="Reuse existing behavioral_analysis_report.json")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    kt1_dir = (args.kt1_dir or (project_root / "KT1")).resolve()
    ml_root = project_root / "ml_pipeline"
    results_dir = ml_root / "results"
    figures_dir = results_dir / "figures"
    reports_dir = results_dir / "reports"
    processed_dir = ml_root / "data" / "processed"
    splits_dir = ml_root / "data" / "splits"
    artifacts_dir = ml_root / "artifacts" / "ednet_kt1"

    if args.audit_only:
        summary = run_audit(project_root, kt1_dir, results_dir)
        print(json.dumps({
            "mode": "audit-only",
            "total_student_files": summary["total_student_files"],
            "total_interaction_records": summary["total_interaction_records"],
            "contents_metadata_missing_blocker": summary["contents_metadata_missing_blocker"],
        }, indent=2))
        return

    if args.eda_only:
        if not (results_dir / "kt1_audit_summary.json").exists():
            run_audit(project_root, kt1_dir, results_dir)
        figs = generate_kt1_eda_figures(results_dir, figures_dir)
        print(json.dumps({"mode": "eda-only", "generated_figures": figs}, indent=2))
        return

    if args.validate_metadata:
        report = validate_metadata(project_root, kt1_dir, args.questions_csv, artifacts_dir=artifacts_dir)
        _write_artifact_manifest(artifacts_dir, results_dir / "kt1_audit_summary.json", report)
        print(json.dumps(report, indent=2))
        if not report["supervised_training_ready"]:
            sys.exit(2)
        return

    if args.behavioral_only:
        from behavioral_analysis import run_behavioral_analysis

        rep = run_behavioral_analysis(
            kt1_dir=kt1_dir,
            artifacts_dir=artifacts_dir,
            figures_dir=figures_dir,
            sample_students=args.sample_students,
        )
        meta_report = validate_metadata(project_root, kt1_dir, args.questions_csv, artifacts_dir=artifacts_dir)
        _write_artifact_manifest(artifacts_dir, results_dir / "kt1_audit_summary.json", meta_report)
        print(json.dumps({"mode": "behavioral-only", "scope": rep["scope"], "selected_k": rep["unsupervised_clustering"]["selected_k"]}, indent=2))
        return

    # Full workflow
    if not args.skip_audit or not (results_dir / "kt1_audit_summary.json").exists():
        run_audit(project_root, kt1_dir, results_dir)

    generate_kt1_eda_figures(results_dir, figures_dir)

    if not args.skip_behavioral or not (artifacts_dir / "behavioral_analysis_report.json").exists():
        from behavioral_analysis import run_behavioral_analysis

        run_behavioral_analysis(
            kt1_dir=kt1_dir,
            artifacts_dir=artifacts_dir,
            figures_dir=figures_dir,
            sample_students=args.sample_students,
        )

    resolved_csv = args.questions_csv or discover_questions_csv(project_root, kt1_dir)
    meta_report = validate_metadata(project_root, kt1_dir, resolved_csv, artifacts_dir=artifacts_dir)

    try:
        prep_summary = run_preprocessing(
            kt1_dir,
            resolved_csv,
            processed_dir,
            splits_dir,
            max_students=args.max_students,
        )
    except MetadataBlockerError as exc:
        _write_artifact_manifest(artifacts_dir, results_dir / "kt1_audit_summary.json", meta_report)
        print(f"\n{exc}", file=sys.stderr)
        print(
            "Completed feasible non-target workflow (audit, EDA figures, label-free behavioral "
            "analysis & unsupervised clustering). Supervised training halted cleanly without creating fake artifacts.",
            file=sys.stderr,
        )
        sys.exit(2)

    # Proceed with supervised training, evaluation, SHAP, and research validation
    import pandas as pd
    from evaluate import evaluate_all_models, generate_target_eda_figures
    from research_validation import run_research_validation
    from train import train_and_tune_models

    proc_df = pd.read_parquet(processed_dir / "ednet_kt1_processed.parquet")
    generate_target_eda_figures(proc_df, figures_dir)

    protocol_evals: dict[str, Any] = {}
    training_summary: dict[str, Any] = {}
    for split_tag in ("chrono", "student"):
        tr_df = pd.read_parquet(splits_dir / f"{split_tag}_train.parquet")
        va_df = pd.read_parquet(splits_dir / f"{split_tag}_val.parquet")
        te_df = pd.read_parquet(splits_dir / f"{split_tag}_test.parquet")
        train_and_tune_models(tr_df, va_df, artifacts_dir, split_tag=split_tag)
        training_summary[split_tag] = json.loads((artifacts_dir / f"training_manifest_{split_tag}.json").read_text(encoding="utf-8"))
        protocol_evals[split_tag] = evaluate_all_models(
            artifacts_dir / f"training_manifest_{split_tag}.json",
            tr_df,
            va_df,
            te_df,
            results_dir,
            figures_dir,
            artifacts_dir,
        )

    research_val = run_research_validation(
        processed_dir / "ednet_kt1_processed.parquet",
        splits_dir,
        artifacts_dir,
        figures_dir,
    )

    # Consolidate canonical JSON outputs requested under ml_pipeline/artifacts/ednet_kt1/
    (artifacts_dir / "training_metrics.json").write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
    (artifacts_dir / "evaluation_metrics.json").write_text(json.dumps(protocol_evals, indent=2), encoding="utf-8")

    comp_rows = []
    for proto, eval_res in protocol_evals.items():
        for mname, mvals in eval_res["models"].items():
            te = mvals["test"]
            comp_rows.append({
                "protocol": proto,
                "model": mname,
                "accuracy": te["accuracy"],
                "precision": te["precision"],
                "recall": te["recall"],
                "specificity": te["specificity"],
                "f1_score": te["f1_score"],
                "roc_auc": te["roc_auc"],
                "pr_auc": te["pr_auc"],
                "brier_score": te["brier_score"],
                "calibration_ece": te["calibration_ece"],
                "train_duration_sec": mvals["train_duration_sec"],
                "inference_time_ms": te["inference_time_ms"],
                "model_size_bytes": mvals["model_size_bytes"],
                "generalization_gap_acc": mvals["generalization_gap_acc"],
            })
    (artifacts_dir / "model_comparison.json").write_text(json.dumps(comp_rows, indent=2), encoding="utf-8")

    reports_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# EdNet-KT1 Supervised Training & Evaluation Summary",
        "",
        f"- **Sample Scope:** `{prep_summary['files_processed']:,}` of `{prep_summary['total_corpus_student_files']:,}` real students (`{prep_summary['kept_rows']:,}` kept interactions; sampling: `{prep_summary['sampling_strategy']}`)",
        f"- **Target Distribution (`is_correct`):** `{prep_summary['target_distribution']}`",
        f"- **Best Model (`student` protocol):** `{protocol_evals['student']['best_model']}` -> `{protocol_evals['student']['best_model_path']}`",
        "",
        "| Protocol | Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Gen Gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comp_rows:
        md_lines.append(
            f"| {r['protocol']} | {r['model']} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['specificity']:.4f} | {r['f1_score']:.4f} | "
            f"{r['roc_auc'] if r['roc_auc'] is not None else 'N/A'} | "
            f"{r['pr_auc'] if r['pr_auc'] is not None else 'N/A'} | {r['generalization_gap_acc']:+.4f} |"
        )
    (reports_dir / "ednet_evaluation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _write_artifact_manifest(
        artifacts_dir,
        results_dir / "kt1_audit_summary.json",
        meta_report,
        supervised_outputs={
            "preprocessing_summary": prep_summary,
            "best_model_path": protocol_evals["student"]["best_model_path"],
            "model_metadata": str(artifacts_dir / "model_metadata.json"),
            "training_metrics": str(artifacts_dir / "training_metrics.json"),
            "evaluation_metrics": str(artifacts_dir / "evaluation_metrics.json"),
            "model_comparison": str(artifacts_dir / "model_comparison.json"),
            "research_validation_report": str(artifacts_dir / "research_validation_report.json"),
            "evaluation_markdown": str(reports_dir / "ednet_evaluation_summary.md"),
        },
    )
    print(json.dumps({
        "status": "SUPERVISED_PIPELINE_COMPLETED",
        "kept_rows": prep_summary["kept_rows"],
        "best_student_model": protocol_evals["student"]["best_model"],
        "best_chrono_model": protocol_evals["chrono"]["best_model"],
        "seed_stability_roc_auc": f"{research_val['repeated_seed_stability']['roc_auc_mean']} +- {research_val['repeated_seed_stability']['roc_auc_std']}",
    }, indent=2))


if __name__ == "__main__":
    main()
