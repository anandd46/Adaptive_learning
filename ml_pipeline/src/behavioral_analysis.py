"""
EdNet-KT1 Label-Free Behavioral Analysis, Unsupervised Clustering & Anomaly Detection.

Executed when official `questions.csv` answer keys are unavailable (and as an
exploratory companion module). Operates ONLY on verified raw KT1 interaction data:
  - Never fabricates `correct_answer`, `is_correct`, or supervised accuracy/F1.
  - Computes real per-student behavioral summaries via causal label-free features.
  - Evaluates K-Means engagement archetypes strictly using unsupervised metrics
    (Silhouette Score, Calinski-Harabasz Index, Davies-Bouldin Index).
  - Evaluates response-time anomalies via IsolationForest + rule thresholds on a
    clearly documented representative student sample (never claimed as full-corpus).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
sys.path.insert(0, str(SRC_DIR))

from feature_engineering import (  # noqa: E402
    EXCLUDED_FEATURES,
    RAW_BEHAVIORAL_FEATURE_COLUMNS,
    SUPERVISED_HISTORY_FEATURE_COLUMNS,
    build_raw_behavioral_rows,
)


def run_behavioral_analysis(
    kt1_dir: Path,
    artifacts_dir: Path,
    figures_dir: Path,
    sample_students: int = 10000,
    min_interactions_for_clustering: int = 5,
    max_anomaly_interactions: int = 50000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Sample real students deterministically across the full KT1 corpus, extract
    label-free behavioral & causal raw features, run unsupervised clustering and
    response-time anomaly detection, and save JSON reports + PNG visualizations.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(f for f in os.listdir(kt1_dir) if f.endswith(".csv"))
    total_files = len(all_files)
    if total_files == 0:
        raise FileNotFoundError(f"No CSV files found inside {kt1_dir}")

    rng = np.random.default_rng(seed)
    n_sample = min(sample_students, total_files)
    sampled_indices = sorted(rng.choice(total_files, size=n_sample, replace=False).tolist())
    sampled_files = [all_files[i] for i in sampled_indices]

    student_summaries: list[dict[str, Any]] = []
    interaction_samples: list[dict[str, Any]] = []
    monthly_counts: Counter[str] = Counter()
    attempt_num_counts: Counter[int] = Counter()
    raw_zero_ms = 0
    raw_gt_1h_ms = 0
    raw_total_rows = 0

    for fn in sampled_files:
        uid = Path(fn).stem
        with open(kt1_dir / fn, "r", encoding="utf-8", errors="replace") as f:
            raw_rows = list(csv.DictReader(f))

        if not raw_rows:
            continue

        # Raw audit stats including idle outliers before capping
        ts_list: list[int] = []
        el_all: list[int] = []
        qids: list[str] = []
        sols: set[str] = set()
        for r in raw_rows:
            raw_total_rows += 1
            try:
                ts = int(r["timestamp"])
                el = int(r["elapsed_time"])
            except (KeyError, TypeError, ValueError):
                continue
            ts_list.append(ts)
            el_all.append(el)
            qids.append((r.get("question_id") or "").strip())
            sols.add((r.get("solving_id") or "").strip())
            if el == 0:
                raw_zero_ms += 1
            if el > 3_600_000:
                raw_gt_1h_ms += 1
            ym = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime("%Y-%m")
            monthly_counts[ym] += 1

        if not ts_list:
            continue

        # Build causal label-free interaction features
        raw_feat_rows, _ = build_raw_behavioral_rows(uid, raw_rows)
        for row in raw_feat_rows:
            q_att = min(int(row["question_attempt_number"]), 6)
            attempt_num_counts[q_att] += 1
            if len(interaction_samples) < max_anomaly_interactions:
                interaction_samples.append(row)

        n_int = len(ts_list)
        n_uq = len(set(q for q in qids if q))
        n_sol = max(len(sols), 1)
        el_arr = np.array(el_all, dtype=np.float64)
        span_days = max(0.0, (max(ts_list) - min(ts_list)) / 86_400_000.0)

        student_summaries.append({
            "user_id": uid,
            "total_interactions": n_int,
            "unique_questions": n_uq,
            "repeat_attempt_rate": round(1.0 - (n_uq / n_int), 4) if n_int > 0 else 0.0,
            "unique_sessions": n_sol,
            "mean_questions_per_session": round(n_int / n_sol, 3),
            "median_elapsed_ms": float(np.median(el_arr)),
            "mean_elapsed_ms": float(np.mean(el_arr)),
            "p95_elapsed_ms": float(np.percentile(el_arr, 95)),
            "zero_elapsed_rate": round(float(np.mean(el_arr == 0)), 4),
            "outlier_gt1h_rate": round(float(np.mean(el_arr > 3_600_000)), 4),
            "active_span_days": round(span_days, 3),
        })

    stu_df = pd.DataFrame(student_summaries)

    # ── Unsupervised K-Means Clustering (students with >= min_interactions) ──
    elig = stu_df[stu_df["total_interactions"] >= min_interactions_for_clustering].copy()
    clustering_report: dict[str, Any] = {
        "task_type": "UNSUPERVISED_BEHAVIORAL_CLUSTERING (NOT_CORRECTNESS_PREDICTION)",
        "eligible_students": int(len(elig)),
        "min_interactions_filter": min_interactions_for_clustering,
        "candidates": [],
        "selected_k": None,
        "clusters": [],
    }

    if len(elig) >= 30:
        feat_mat = pd.DataFrame({
            "log1p_interactions": np.log1p(elig["total_interactions"]),
            "log1p_unique_questions": np.log1p(elig["unique_questions"]),
            "repeat_attempt_rate": elig["repeat_attempt_rate"],
            "log1p_median_elapsed_ms": np.log1p(np.clip(elig["median_elapsed_ms"], 0, 3_600_000)),
            "log1p_active_span_days": np.log1p(elig["active_span_days"]),
            "mean_questions_per_session": np.clip(elig["mean_questions_per_session"], 1.0, 50.0),
        })
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(feat_mat)

        best_sil = -1.0
        best_labels = None
        best_k = 3
        for k in (2, 3, 4, 5, 6):
            if k >= len(elig):
                continue
            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(X_scaled)
            sil = float(silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=seed))
            ch = float(calinski_harabasz_score(X_scaled, labels))
            db = float(davies_bouldin_score(X_scaled, labels))
            clustering_report["candidates"].append({
                "k": k,
                "silhouette_score": round(sil, 4),
                "calinski_harabasz_score": round(ch, 2),
                "davies_bouldin_score": round(db, 4),
            })
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_labels = labels

        if best_labels is not None:
            elig["cluster"] = best_labels
            clustering_report["selected_k"] = best_k
            for cid in sorted(elig["cluster"].unique()):
                sub = elig[elig["cluster"] == cid]
                clustering_report["clusters"].append({
                    "cluster_id": int(cid),
                    "student_count": int(len(sub)),
                    "share_pct": round(100.0 * len(sub) / len(elig), 2),
                    "median_interactions": float(sub["total_interactions"].median()),
                    "median_unique_questions": float(sub["unique_questions"].median()),
                    "mean_repeat_rate": round(float(sub["repeat_attempt_rate"].mean()), 4),
                    "median_elapsed_ms": float(sub["median_elapsed_ms"].median()),
                    "median_span_days": round(float(sub["active_span_days"].median()), 2),
                    "mean_q_per_session": round(float(sub["mean_questions_per_session"].mean()), 2),
                })

            # Plot 1: Unsupervised Behavioral Clusters (PCA 2D projection + cluster sizes)
            pca = PCA(n_components=2, random_state=seed)
            coords = pca.fit_transform(X_scaled)
            plt.figure(figsize=(8, 5.5))
            scatter = plt.scatter(coords[:, 0], coords[:, 1], c=best_labels, cmap="viridis", s=10, alpha=0.55)
            plt.colorbar(scatter, label="Behavioral Cluster ID")
            plt.title(
                f"EdNet-KT1 Unsupervised Engagement Clusters (k={best_k}, "
                f"N={len(elig):,} sampled students, Silhouette={best_sil:.3f})"
            )
            plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
            plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
            plt.grid(alpha=0.2)
            plt.tight_layout()
            plt.savefig(figures_dir / "unsupervised_behavioral_clusters.png", dpi=150)
            plt.close()

    # ── Unsupervised Response-Time Anomaly Detection ──────────────────────────
    anomaly_report: dict[str, Any] = {
        "task_type": "UNSUPERVISED_ANOMALY_DETECTION (NOT_SUPERVISED_ACCURACY)",
        "raw_sampled_interactions": raw_total_rows,
        "rule_based_zero_ms_count": raw_zero_ms,
        "rule_based_zero_ms_rate": round(raw_zero_ms / raw_total_rows, 5) if raw_total_rows else 0.0,
        "rule_based_idle_gt_1h_count": raw_gt_1h_ms,
        "rule_based_idle_gt_1h_rate": round(raw_gt_1h_ms / raw_total_rows, 5) if raw_total_rows else 0.0,
        "isolation_forest_sample_size": len(interaction_samples),
        "isolation_forest_contamination": 0.05,
        "isolation_forest_flagged_count": 0,
        "isolation_forest_flagged_median_elapsed_ms": None,
        "isolation_forest_normal_median_elapsed_ms": None,
    }

    if len(interaction_samples) >= 50:
        int_df = pd.DataFrame(interaction_samples)
        anom_feats = pd.DataFrame({
            "log1p_elapsed_ms": np.log1p(np.clip(int_df["elapsed_time"], 0, 3_600_000)),
            "total_attempts": np.log1p(int_df["total_attempts"]),
            "question_attempt_number": int_df["question_attempt_number"],
            "session_question_index": int_df["session_question_index"],
            "log1p_gap_sec": np.log1p(int_df["inter_attempt_gap_seconds"]),
        })
        X_a = StandardScaler().fit_transform(anom_feats)
        iso = IsolationForest(contamination=0.05, random_state=seed)
        preds = iso.fit_predict(X_a)  # -1 = anomaly, 1 = normal
        scores = iso.decision_function(X_a)
        flagged = int_df[preds == -1]
        normal = int_df[preds == 1]
        anomaly_report["isolation_forest_flagged_count"] = int(len(flagged))
        anomaly_report["isolation_forest_flagged_median_elapsed_ms"] = float(flagged["elapsed_time"].median()) if not flagged.empty else None
        anomaly_report["isolation_forest_normal_median_elapsed_ms"] = float(normal["elapsed_time"].median()) if not normal.empty else None

        plt.figure(figsize=(8, 5))
        plt.hist(scores[preds == 1], bins=40, alpha=0.7, label="Normal Pacing", color="#0284c7")
        plt.hist(scores[preds == -1], bins=30, alpha=0.8, label="Flagged Anomaly (5%)", color="#dc2626")
        plt.title(f"EdNet-KT1 IsolationForest Pacing Anomaly Scores (N={len(int_df):,} interactions)")
        plt.xlabel("IsolationForest Decision Score (lower = more anomalous)")
        plt.ylabel("Interaction Count")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / "response_time_anomalies.png", dpi=150)
        plt.close()

    # ── Additional Real-Data Behavioral Plots ─────────────────────────────────
    if monthly_counts:
        months = sorted(monthly_counts.keys())
        mvals = [monthly_counts[m] for m in months]
        plt.figure(figsize=(10, 4.5))
        plt.plot(months, mvals, marker="o", color="#2563eb", linewidth=1.8)
        plt.title(f"EdNet-KT1 Monthly Activity Timeline ({n_sample:,} sampled students)")
        plt.xlabel("Month (UTC)")
        plt.ylabel("Interactions")
        step = max(1, len(months) // 12)
        plt.xticks(range(0, len(months), step), [months[i] for i in range(0, len(months), step)], rotation=35)
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / "monthly_activity_timeline.png", dpi=150)
        plt.close()

    if attempt_num_counts:
        keys = sorted(attempt_num_counts.keys())
        labels = [str(k) if k < 6 else "6+" for k in keys]
        vals = [attempt_num_counts[k] for k in keys]
        plt.figure(figsize=(7.5, 4.5))
        plt.bar(labels, vals, color="#0d9488", edgecolor="white")
        plt.title(f"EdNet-KT1 Per-Question Attempt Number Distribution ({n_sample:,} sampled students)")
        plt.xlabel("Question Attempt Sequence for Same Student (question_attempt_number)")
        plt.ylabel("Interactions")
        plt.yscale("log")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(figures_dir / "attempt_frequency_and_repeats.png", dpi=150)
        plt.close()

    report = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "scope": {
            "total_students_in_corpus": total_files,
            "sampled_students_requested": sample_students,
            "sampled_students_processed": int(len(stu_df)),
            "raw_interactions_in_sample": raw_total_rows,
            "random_seed": seed,
            "note": "Representative deterministic sample of real KT1 files; never claimed as full 784,309-student run.",
        },
        "label_free_features_computed": RAW_BEHAVIORAL_FEATURE_COLUMNS,
        "blocked_supervised_features": SUPERVISED_HISTORY_FEATURE_COLUMNS,
        "student_behavioral_summary": {
            "median_total_interactions": float(stu_df["total_interactions"].median()),
            "mean_total_interactions": round(float(stu_df["total_interactions"].mean()), 2),
            "median_unique_questions": float(stu_df["unique_questions"].median()),
            "mean_repeat_attempt_rate": round(float(stu_df["repeat_attempt_rate"].mean()), 4),
            "median_sessions_per_student": float(stu_df["unique_sessions"].median()),
            "median_questions_per_session": round(float(stu_df["mean_questions_per_session"].median()), 2),
            "median_elapsed_ms": float(stu_df["median_elapsed_ms"].median()),
            "median_active_span_days": round(float(stu_df["active_span_days"].median()), 3),
        },
        "unsupervised_clustering": clustering_report,
        "anomaly_detection": anomaly_report,
    }

    with open(artifacts_dir / "behavioral_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Also write feature_schema.json and manifest.json inside ml_pipeline/artifacts/ednet_kt1/
    with open(artifacts_dir / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "raw_behavioral_features": RAW_BEHAVIORAL_FEATURE_COLUMNS,
                "supervised_history_features": SUPERVISED_HISTORY_FEATURE_COLUMNS,
                "excluded_features": EXCLUDED_FEATURES,
                "supervised_target": "is_correct (BLOCKED: questions.csv unavailable)",
            },
            f,
            indent=2,
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run label-free EdNet-KT1 behavioral & unsupervised analysis.")
    parser.add_argument("--kt1-dir", type=Path, default=PROJECT_ROOT / "KT1")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "results" / "figures")
    parser.add_argument("--sample-students", type=int, default=10000)
    args = parser.parse_args()
    res = run_behavioral_analysis(
        kt1_dir=args.kt1_dir,
        artifacts_dir=args.artifacts_dir,
        figures_dir=args.figures_dir,
        sample_students=args.sample_students,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
