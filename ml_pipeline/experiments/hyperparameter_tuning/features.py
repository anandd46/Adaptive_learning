"""
Causal Feature Engineering & Train-Only Item/Metadata Encoding for EdNet-KT1 Experiments.

Every derived feature strictly uses information available BEFORE the current interaction
or smoothed statistics fitted EXCLUSIVELY on the training split (never val/test).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FORBIDDEN_LEAKY_COLUMNS = {"user_answer", "correct_answer", "is_correct", "user_id", "solving_id", "question_id", "timestamp", "timestamp_utc", "question_tag", "bundle_id"}

EXPERIMENT_A_BASELINE = [
    "elapsed_time",
    "total_attempts",
    "previous_accuracy",
    "recent_accuracy",
    "average_response_time",
    "consecutive_wrong",
    "question_attempt_number",
    "rolling_recent_response_time",
    "inter_attempt_gap_seconds",
    "session_question_index",
]

EXPERIMENT_B_HISTORICAL = [
    "total_attempts",
    "previous_accuracy",
    "recent_accuracy",
    "consecutive_wrong",
    "question_attempt_number",
    "accuracy_trend",
    "same_part_prior_accuracy",
    "same_part_prior_attempts",
]

EXPERIMENT_C_RESPONSE_TIME = [
    "elapsed_time",
    "log_elapsed_time",
    "average_response_time",
    "rolling_recent_response_time",
    "inter_attempt_gap_seconds",
    "rt_ratio",
    "rt_diff_from_recent",
]

EXPERIMENT_D_SESSION_BEHAVIOR = [
    "session_question_index",
    "total_attempts",
    "inter_attempt_gap_seconds",
    "question_attempt_number",
    "bundle_size",
]

EXPERIMENT_E_QUESTION_METADATA = [
    "toeic_part",
    "bundle_size",
    "tag_count",
    "train_question_pass_rate",
    "train_bundle_pass_rate",
    "train_part_pass_rate",
    "train_question_avg_rt",
]

EXPERIMENT_F_COMBINED = [
    "elapsed_time",
    "log_elapsed_time",
    "total_attempts",
    "previous_accuracy",
    "recent_accuracy",
    "accuracy_trend",
    "same_part_prior_accuracy",
    "same_part_prior_attempts",
    "average_response_time",
    "rolling_recent_response_time",
    "rt_ratio",
    "rt_diff_from_recent",
    "inter_attempt_gap_seconds",
    "consecutive_wrong",
    "question_attempt_number",
    "session_question_index",
    "toeic_part",
    "bundle_size",
    "tag_count",
    "train_question_pass_rate",
    "train_bundle_pass_rate",
    "train_part_pass_rate",
    "train_question_avg_rt",
    "rt_vs_item_avg",
]

EXPERIMENTS_MAP: dict[str, list[str]] = {
    "Exp_A_Baseline_10": EXPERIMENT_A_BASELINE,
    "Exp_B_Historical_Perf": EXPERIMENT_B_HISTORICAL,
    "Exp_C_Response_Time": EXPERIMENT_C_RESPONSE_TIME,
    "Exp_D_Session_Behavior": EXPERIMENT_D_SESSION_BEHAVIOR,
    "Exp_E_Question_Metadata": EXPERIMENT_E_QUESTION_METADATA,
    "Exp_F_Combined_All": EXPERIMENT_F_COMBINED,
}


def load_question_content_lookup(questions_csv: Path) -> pd.DataFrame:
    """Load static pre-submission item metadata (bundle_id, bundle_size, tag_count, toeic_part)."""
    qdf = pd.read_csv(questions_csv)
    qdf["question_id"] = qdf["question_id"].astype(str).str.strip()
    qdf["bundle_id"] = qdf["bundle_id"].fillna("b_unknown").astype(str).str.strip()
    bundle_sizes = qdf.groupby("bundle_id")["question_id"].transform("count")
    qdf["bundle_size"] = bundle_sizes.astype(np.int32)
    qdf["tag_count"] = qdf["tags"].fillna("").astype(str).apply(
        lambda s: len([t for t in s.split(";") if t.strip() and t.strip() != "-1"])
    ).astype(np.int32)
    qdf["toeic_part_meta"] = pd.to_numeric(qdf["part"], errors="coerce").fillna(0).astype(np.int32)
    return qdf[["question_id", "bundle_id", "bundle_size", "tag_count", "toeic_part_meta"]].drop_duplicates("question_id")


def enrich_full_dataset_causal_features(df: pd.DataFrame, questions_csv: Path) -> pd.DataFrame:
    """
    Add strictly causal student history features & static item metadata to the processed dataset.
    Preserves chronological order per student when computing part-level cumulative history.
    Does NOT use train/val/test target encoding yet (that happens inside TrainStatsEncoder).
    """
    content = load_question_content_lookup(questions_csv)
    out = df.merge(content, on="question_id", how="left")
    out["bundle_id"] = out["bundle_id"].fillna("b_unknown")
    out["bundle_size"] = out["bundle_size"].fillna(1).astype(np.int32)
    out["tag_count"] = out["tag_count"].fillna(0).astype(np.int32)
    if "toeic_part" not in out.columns:
        out["toeic_part"] = out["toeic_part_meta"].fillna(0).astype(np.int32)

    # Sort chronologically within each student for causal vectorized part-level history
    out = out.sort_values(["user_id", "timestamp", "solving_id"]).reset_index(drop=True)
    grp = out.groupby(["user_id", "toeic_part"], sort=False)
    prior_part_cnt = grp.cumcount()
    cum_part_corr = grp["is_correct"].cumsum() - out["is_correct"]
    out["same_part_prior_attempts"] = prior_part_cnt.astype(np.int32)
    out["same_part_prior_accuracy"] = np.where(
        prior_part_cnt > 0,
        cum_part_corr / np.maximum(prior_part_cnt, 1),
        out["previous_accuracy"],
    ).astype(np.float32)

    # Strictly causal student behavior transforms
    out["accuracy_trend"] = (out["recent_accuracy"] - out["previous_accuracy"]).astype(np.float32)
    out["log_elapsed_time"] = np.log1p(np.clip(out["elapsed_time"], 0, 3_600_000)).astype(np.float32)
    denom_rt = np.where(out["total_attempts"] > 0, np.maximum(out["average_response_time"], 1000.0), np.maximum(out["elapsed_time"], 1000.0))
    out["rt_ratio"] = np.clip(out["elapsed_time"] / denom_rt, 0.0, 20.0).astype(np.float32)
    out["rt_diff_from_recent"] = np.where(
        out["total_attempts"] > 0,
        out["elapsed_time"] - out["rolling_recent_response_time"],
        0.0,
    ).astype(np.float32)
    return out


@dataclass
class TrainStatsEncoder:
    """
    Fits Laplace-smoothed pass rates & mean response time strictly on train_df.
    Guarantees zero validation/test target leakage during transform().
    """
    m_item: float = 20.0
    m_bundle: float = 20.0
    m_part: float = 50.0
    global_pass_rate_: float = 0.5
    global_avg_rt_: float = 21000.0
    item_pass_map_: dict[str, float] = field(default_factory=dict)
    bundle_pass_map_: dict[str, float] = field(default_factory=dict)
    part_pass_map_: dict[int, float] = field(default_factory=dict)
    item_rt_map_: dict[str, float] = field(default_factory=dict)

    def fit(self, train_df: pd.DataFrame) -> "TrainStatsEncoder":
        self.global_pass_rate_ = float(train_df["is_correct"].mean())
        self.global_avg_rt_ = float(train_df["elapsed_time"].mean())

        q_stats = train_df.groupby("question_id").agg(
            n=("is_correct", "count"),
            k=("is_correct", "sum"),
            rt=("elapsed_time", "mean"),
        )
        self.item_pass_map_ = {
            str(q): float((row["k"] + self.m_item * self.global_pass_rate_) / (row["n"] + self.m_item))
            for q, row in q_stats.iterrows()
        }
        self.item_rt_map_ = {
            str(q): float((row["rt"] * row["n"] + 5.0 * self.global_avg_rt_) / (row["n"] + 5.0))
            for q, row in q_stats.iterrows()
        }

        b_stats = train_df.groupby("bundle_id").agg(n=("is_correct", "count"), k=("is_correct", "sum"))
        self.bundle_pass_map_ = {
            str(b): float((row["k"] + self.m_bundle * self.global_pass_rate_) / (row["n"] + self.m_bundle))
            for b, row in b_stats.iterrows()
        }

        p_stats = train_df.groupby("toeic_part").agg(n=("is_correct", "count"), k=("is_correct", "sum"))
        self.part_pass_map_ = {
            int(p): float((row["k"] + self.m_part * self.global_pass_rate_) / (row["n"] + self.m_part))
            for p, row in p_stats.iterrows()
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["train_question_pass_rate"] = out["question_id"].map(self.item_pass_map_).fillna(self.global_pass_rate_).astype(np.float32)
        out["train_bundle_pass_rate"] = out["bundle_id"].map(self.bundle_pass_map_).fillna(self.global_pass_rate_).astype(np.float32)
        out["train_part_pass_rate"] = out["toeic_part"].map(self.part_pass_map_).fillna(self.global_pass_rate_).astype(np.float32)
        out["train_question_avg_rt"] = out["question_id"].map(self.item_rt_map_).fillna(self.global_avg_rt_).astype(np.float32)
        out["rt_vs_item_avg"] = np.clip(
            out["elapsed_time"] / np.maximum(out["train_question_avg_rt"], 1000.0),
            0.0,
            20.0,
        ).astype(np.float32)
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)


def assert_no_leakage_columns(feature_cols: list[str]) -> None:
    leaked = FORBIDDEN_LEAKY_COLUMNS.intersection(feature_cols)
    if leaked:
        raise ValueError(f"Leakage guard triggered: forbidden columns in feature set: {sorted(leaked)}")
