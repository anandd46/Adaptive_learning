"""
EdNet-KT1 Preprocessing, Metadata Validation & Leakage-Safe Split Pipeline.

Requires verified official EdNet Contents metadata (questions.csv) to derive
`correct_answer`, `is_correct`, and `question_tag`. Never fabricates targets.
Uses portable project-root defaults instead of hardcoded machine paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
sys.path.insert(0, str(SRC_DIR))

from feature_engineering import (  # noqa: E402
    PROCESSED_SCHEMA_COLUMNS,
    VALID_ANSWERS,
    build_student_feature_rows,
)


class MetadataBlockerError(FileNotFoundError):
    """Raised when EdNet Contents questions.csv metadata is missing or invalid."""


def discover_questions_csv(project_root: Path, kt1_dir: Path | None = None) -> Path | None:
    """Recursively search project_root and kt1_dir for an official questions.csv file."""
    skip = {"node_modules", "venv", ".venv", ".git", ".pytest_cache", "__pycache__", "chroma_db"}
    candidates: list[Path] = []
    roots = [project_root]
    if kt1_dir is not None and kt1_dir.exists() and project_root not in kt1_dir.parents:
        roots.append(kt1_dir)

    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip]
            # Avoid scanning 784k u*.csv inside KT1 root, but still enter any subdirectories if present
            for fn in filenames:
                if fn.lower() == "questions.csv":
                    candidates.append(Path(dirpath) / fn)
            if Path(dirpath).name == "KT1":
                # Only recurse into subdirs of KT1 (if any), files inside KT1 root checked above
                continue
    return sorted(candidates)[0] if candidates else None


def load_questions_metadata(questions_csv: Path | None) -> dict[str, dict[str, Any]]:
    """
    Load EdNet Contents questions.csv mapping question_id -> {correct_answer, tags, part, bundle_id}.
    Raises MetadataBlockerError if file is missing, unreadable, or lacks trustworthy correct_answer values.
    """
    if questions_csv is None or not questions_csv.exists():
        raise MetadataBlockerError(
            "BLOCKER: EdNet Contents metadata (questions.csv) not found. "
            "Cannot derive `correct_answer`, `is_correct`, or `question_tag` without "
            "official question metadata. Do NOT fabricate correct answers."
        )

    df = pd.read_csv(questions_csv)
    required = {"question_id", "correct_answer"}
    if not required.issubset(set(df.columns)):
        raise MetadataBlockerError(
            f"BLOCKER: {questions_csv} missing required columns {sorted(required)}; found {list(df.columns)}"
        )

    meta: dict[str, dict[str, Any]] = {}
    valid_answer_count = 0
    for row in df.to_dict(orient="records"):
        qid = str(row["question_id"]).strip()
        corr = str(row.get("correct_answer", "")).strip().lower()
        if corr in VALID_ANSWERS:
            valid_answer_count += 1
        meta[qid] = {
            "correct_answer": corr,
            "tags": str(row.get("tags", "")),
            "part": row.get("part"),
            "bundle_id": row.get("bundle_id"),
        }

    if valid_answer_count == 0:
        raise MetadataBlockerError(
            f"BLOCKER: {questions_csv} contains 0 rows with valid correct_answer in {sorted(VALID_ANSWERS)}."
        )
    return meta


def validate_metadata(
    project_root: Path,
    kt1_dir: Path,
    questions_csv: Path | None = None,
    artifacts_dir: Path | None = None,
    sample_files: int = 200,
) -> dict[str, Any]:
    """
    Validate EdNet Contents metadata availability, schema integrity, valid answer keys,
    and question_id overlap against real sampled KT1 interaction files.
    """
    resolved_csv = questions_csv or discover_questions_csv(project_root, kt1_dir)
    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "project_root": str(project_root),
        "kt1_dir": str(kt1_dir),
        "questions_csv_searched": True,
        "questions_csv_path": str(resolved_csv) if resolved_csv else None,
        "metadata_found": bool(resolved_csv and resolved_csv.exists()),
        "supervised_training_ready": False,
        "blocker_reason": None,
        "schema_valid": False,
        "question_count_in_metadata": 0,
        "valid_answer_rows": 0,
        "sampled_kt1_questions": 0,
        "matched_kt1_questions": 0,
        "question_match_rate": 0.0,
        "provenance": "NOT AVAILABLE — EdNet Contents (questions.csv) not present in repository",
    }

    # Sample question_ids from actual KT1 files to verify match readiness
    sampled_qids: set[str] = set()
    if kt1_dir.exists():
        files = sorted(f for f in os.listdir(kt1_dir) if f.endswith(".csv"))[:sample_files]
        for fn in files:
            with open(kt1_dir / fn, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    q = (row.get("question_id") or "").strip()
                    if q:
                        sampled_qids.add(q)
    report["sampled_kt1_questions"] = len(sampled_qids)

    try:
        meta = load_questions_metadata(resolved_csv)
    except MetadataBlockerError as exc:
        report["blocker_reason"] = str(exc)
    else:
        matched = len(sampled_qids.intersection(meta.keys()))
        report["schema_valid"] = True
        report["question_count_in_metadata"] = len(meta)
        report["valid_answer_rows"] = sum(
            1 for v in meta.values() if v.get("correct_answer") in VALID_ANSWERS
        )
        report["matched_kt1_questions"] = matched
        report["question_match_rate"] = round(matched / len(sampled_qids), 4) if sampled_qids else 0.0
        report["supervised_training_ready"] = matched > 0
        report["provenance"] = f"Validated CSV metadata loaded from {resolved_csv}"
        if matched == 0:
            report["blocker_reason"] = (
                "questions.csv loaded but 0 sampled KT1 question_ids matched metadata question_id keys."
            )

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / "metadata_validation.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Protocol A: Global chronological split (earliest 80% -> train, next 10% -> val, latest 10% -> test).
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    ordered = df.sort_values(["timestamp", "user_id", "solving_id"]).reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_ratio)
    i_val = int(n * (train_ratio + val_ratio))
    return ordered.iloc[:i_train].copy(), ordered.iloc[i_train:i_val].copy(), ordered.iloc[i_val:].copy()


def student_wise_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Protocol B: Disjoint student-level split (80/10/10 users). No student appears in >1 partition.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    rng = np.random.default_rng(seed)
    users = np.array(sorted(df["user_id"].unique()))
    rng.shuffle(users)
    n_u = len(users)
    u_train = set(users[: int(n_u * train_ratio)])
    u_val = set(users[int(n_u * train_ratio) : int(n_u * (train_ratio + val_ratio))])
    u_test = set(users[int(n_u * (train_ratio + val_ratio)) :])

    return (
        df[df["user_id"].isin(u_train)].copy(),
        df[df["user_id"].isin(u_val)].copy(),
        df[df["user_id"].isin(u_test)].copy(),
    )


def run_preprocessing(
    kt1_dir: Path,
    questions_csv: Path | None,
    processed_dir: Path,
    splits_dir: Path,
    max_students: int | None = None,
    recent_window: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run supervised preprocessing pipeline and save Parquet outputs + stats."""
    question_meta = load_questions_metadata(questions_csv)

    files = sorted(f for f in os.listdir(kt1_dir) if f.endswith(".csv"))
    total_corpus_files = len(files)
    if max_students is not None and max_students < len(files):
        rng_sample = np.random.default_rng(seed)
        idx_sample = sorted(rng_sample.choice(len(files), size=max_students, replace=False).tolist())
        files = [files[i] for i in idx_sample]

    all_rows: list[dict[str, Any]] = []
    agg_stats = {
        "files_processed": 0,
        "raw_rows": 0,
        "dropped_missing_or_invalid": 0,
        "dropped_duplicate": 0,
        "dropped_missing_question_meta": 0,
        "kept_rows": 0,
    }

    for fn in files:
        uid = Path(fn).stem
        with open(kt1_dir / fn, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            raw = list(reader)
        proc, st = build_student_feature_rows(uid, raw, question_meta, recent_window=recent_window)
        all_rows.extend(proc)
        agg_stats["files_processed"] += 1
        for k in ("raw_rows", "dropped_missing_or_invalid", "dropped_duplicate", "dropped_missing_question_meta", "kept_rows"):
            agg_stats[k] += st[k]

    df = pd.DataFrame(all_rows, columns=PROCESSED_SCHEMA_COLUMNS)
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    proc_path = processed_dir / "ednet_kt1_processed.parquet"
    df.to_parquet(proc_path, index=False)

    tr_c, va_c, te_c = chronological_split(df)
    tr_c.to_parquet(splits_dir / "chrono_train.parquet", index=False)
    va_c.to_parquet(splits_dir / "chrono_val.parquet", index=False)
    te_c.to_parquet(splits_dir / "chrono_test.parquet", index=False)

    tr_s, va_s, te_s = student_wise_split(df, seed=seed)
    tr_s.to_parquet(splits_dir / "student_train.parquet", index=False)
    va_s.to_parquet(splits_dir / "student_val.parquet", index=False)
    te_s.to_parquet(splits_dir / "student_test.parquet", index=False)

    summary = {
        **agg_stats,
        "total_corpus_student_files": total_corpus_files,
        "sampling_strategy": f"deterministic_uniform_sample_seed_{seed}" if (max_students is not None and max_students < total_corpus_files) else "full_corpus",
        "processed_path": str(proc_path),
        "unique_students_kept": int(df["user_id"].nunique()) if not df.empty else 0,
        "target_distribution": {int(k): int(v) for k, v in df["is_correct"].value_counts().to_dict().items()} if not df.empty else {},
        "chrono_splits": {
            "train": len(tr_c),
            "val": len(va_c),
            "test": len(te_c),
            "train_students": int(tr_c["user_id"].nunique()) if not tr_c.empty else 0,
            "val_students": int(va_c["user_id"].nunique()) if not va_c.empty else 0,
            "test_students": int(te_c["user_id"].nunique()) if not te_c.empty else 0,
            "train_min_ts": int(tr_c["timestamp"].min()) if not tr_c.empty else None,
            "train_max_ts": int(tr_c["timestamp"].max()) if not tr_c.empty else None,
            "val_min_ts": int(va_c["timestamp"].min()) if not va_c.empty else None,
            "val_max_ts": int(va_c["timestamp"].max()) if not va_c.empty else None,
            "test_min_ts": int(te_c["timestamp"].min()) if not te_c.empty else None,
            "test_max_ts": int(te_c["timestamp"].max()) if not te_c.empty else None,
        },
        "student_splits": {
            "train": len(tr_s),
            "val": len(va_s),
            "test": len(te_s),
            "train_students": int(tr_s["user_id"].nunique()) if not tr_s.empty else 0,
            "val_students": int(va_s["user_id"].nunique()) if not va_s.empty else 0,
            "test_students": int(te_s["user_id"].nunique()) if not te_s.empty else 0,
        },
    }
    with open(processed_dir / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess EdNet-KT1 with verified questions.csv metadata.")
    parser.add_argument("--kt1-dir", type=Path, default=PROJECT_ROOT / "KT1")
    parser.add_argument("--questions-csv", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "data" / "processed")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "ml_pipeline" / "data" / "splits")
    parser.add_argument("--max-students", type=int, default=None)
    args = parser.parse_args()
    try:
        res = run_preprocessing(args.kt1_dir, args.questions_csv, args.processed_dir, args.splits_dir, max_students=args.max_students)
        print(json.dumps(res, indent=2))
    except MetadataBlockerError as exc:
        print(f"\n{exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
