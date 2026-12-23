"""
EdNet-KT1 Exploratory Data Analysis & Visualization Generator.

Generates real, non-fabricated visualizations from the audited KT1 dataset
inside ml_pipeline/results/figures/. When EdNet Contents (questions.csv) is
absent, generates all non-target plots from the whole-dataset audit outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]


def generate_kt1_eda_figures(results_dir: Path, figures_dir: Path) -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "kt1_audit_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run inspect_dataset.py or run_all.py --audit-only first; missing {summary_path}")

    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)

    generated: dict[str, str] = {}

    # 1. Student interaction distribution
    stu_npy = results_dir / "student_interaction_counts.npy"
    if stu_npy.exists():
        stu = np.load(stu_npy)
        plt.figure(figsize=(8, 5))
        clipped = np.clip(stu, 1, np.percentile(stu, 99))
        plt.hist(clipped, bins=50, color="#2563eb", edgecolor="white", alpha=0.85)
        plt.title(f"EdNet-KT1 Student Interaction Distribution (N={len(stu):,} students, capped at P99)")
        plt.xlabel("Interactions per Student (capped at 99th percentile)")
        plt.ylabel("Number of Students")
        plt.yscale("log")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "student_interaction_distribution.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["student_interaction_distribution"] = str(p)

    # 2. Question attempt distribution
    q_json = results_dir / "question_attempt_counts.json"
    if q_json.exists():
        with open(q_json, encoding="utf-8") as f:
            q_counts = json.load(f)
        q_vals = np.array(list(q_counts.values()), dtype=np.int64)
        plt.figure(figsize=(8, 5))
        plt.hist(q_vals, bins=50, color="#0d9488", edgecolor="white", alpha=0.85)
        plt.title(f"EdNet-KT1 Question Attempt Distribution (Q={len(q_vals):,} unique questions)")
        plt.xlabel("Attempts per Question")
        plt.ylabel("Number of Questions")
        plt.yscale("log")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "question_attempt_distribution.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["question_attempt_distribution"] = str(p)

    # 3. Response-time (elapsed_time) distribution
    el_npy = results_dir / "sampled_elapsed_ms.npy"
    if el_npy.exists():
        el = np.load(el_npy)
        el_sec = el[(el >= 0) & (el <= 300_000)] / 1000.0
        plt.figure(figsize=(8, 5))
        plt.hist(el_sec, bins=60, color="#7c3aed", edgecolor="white", alpha=0.85)
        plt.title(f"EdNet-KT1 Response Time Distribution (sampled N={len(el_sec):,}, 0-300s)")
        plt.xlabel("Elapsed Time (seconds)")
        plt.ylabel("Sampled Interaction Count")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "response_time_distribution.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["response_time_distribution"] = str(p)

    # 4. User answer option distribution (a/b/c/d)
    ans_dist = summary.get("user_answer_distribution", {})
    if ans_dist:
        labels = list(ans_dist.keys())[:10]
        vals = [ans_dist[k] for k in labels]
        plt.figure(figsize=(7, 5))
        plt.bar(labels, vals, color="#f59e0b", edgecolor="white")
        plt.title("EdNet-KT1 Submitted Answer Option Distribution (All Files)")
        plt.xlabel("Submitted Option (user_answer)")
        plt.ylabel("Total Interactions")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "user_answer_distribution.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["user_answer_distribution"] = str(p)

    # 5. Missing-value & data-quality analysis
    mv = summary.get("missing_values_by_column", {})
    if mv:
        cols = list(mv.keys())
        counts = [mv[c] for c in cols]
        plt.figure(figsize=(8, 4.5))
        plt.bar(cols, counts, color="#ef4444", edgecolor="white")
        plt.title("EdNet-KT1 Missing Values by Column (Full Audit)")
        plt.xlabel("Column")
        plt.ylabel("Missing Value Count")
        plt.xticks(rotation=20)
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        p = figures_dir / "missing_value_analysis.png"
        plt.savefig(p, dpi=150)
        plt.close()
        generated["missing_value_analysis"] = str(p)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EdNet-KT1 EDA visualizations.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "results")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "results" / "figures")
    args = parser.parse_args()
    out = generate_kt1_eda_figures(args.results_dir, args.figures_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
