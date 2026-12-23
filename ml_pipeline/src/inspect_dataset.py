"""
EdNet-KT1 Full Dataset Audit & Inspection Script (Phase 1 & Phase 2).

Scans all student CSV files in KT1/ (read-only) using parallel worker threads,
checks for EdNet Contents metadata (questions.csv), validates schema and data
quality across 100% of files, and outputs structured statistics to:
  ml_pipeline/results/kt1_audit_summary.json
  ml_pipeline/results/kt1_student_interaction_counts.csv.gz (optional compact stats)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_HEADER = "timestamp,solving_id,question_id,user_answer,elapsed_time"
VALID_ANSWERS = {"a", "b", "c", "d"}
FILENAME_RE = re.compile(r"^u(\d+)\.csv$")


def find_contents_metadata(project_root: Path) -> list[str]:
    """Recursively search project_root for EdNet Contents metadata (questions.csv, etc.)."""
    skip = {"node_modules", "venv", ".git", ".pytest_cache", "KT1", "__pycache__", "chroma_db", "ml_pipeline"}
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(project_root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fn in filenames:
            low = fn.lower()
            if low in ("questions.csv", "lectures.csv", "payments.csv", "contents.zip") or (
                low.endswith(".csv") and ("question" in low or "content" in low or "ednet" in low)
            ):
                found.append(os.path.relpath(os.path.join(dirpath, fn), project_root))
    return sorted(found)


def _process_chunk(args: tuple[str, list[str]]) -> dict[str, Any]:
    """Process a batch of student CSV filenames in a worker thread."""
    kt1_dir, filenames = args
    chunk_files = 0
    chunk_rows = 0
    empty_files: list[str] = []
    bad_headers: list[tuple[str, str]] = []
    malformed_rows = 0
    duplicate_rows = 0
    missing_by_col = [0, 0, 0, 0, 0]  # timestamp, solving_id, question_id, user_answer, elapsed_time
    invalid_answers = 0
    answer_counts: Counter[str] = Counter()
    negative_elapsed = 0
    zero_elapsed = 0
    non_numeric_ts = 0
    non_numeric_elapsed = 0
    non_numeric_solving = 0

    min_ts: int | None = None
    max_ts: int | None = None
    min_elapsed: int | None = None
    max_elapsed: int | None = None

    question_counts: Counter[str] = Counter()
    unique_solving_ids: set[str] = set()
    unique_user_solving_pairs = 0
    student_row_counts: list[int] = []
    # Keep per-file elapsed stats reservoir (first row or sampled values for distribution)
    sampled_elapsed: list[int] = []

    for idx, fn in enumerate(filenames):
        chunk_files += 1
        fpath = os.path.join(kt1_dir, fn)
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                header = f.readline().strip()
                if not header:
                    empty_files.append(fn)
                    student_row_counts.append(0)
                    continue
                if header != EXPECTED_HEADER:
                    bad_headers.append((fn, header))

                seen_lines: set[str] = set()
                user_solvings: set[str] = set()
                stu_rows = 0

                for raw_line in f:
                    line = raw_line.rstrip("\r\n")
                    if not line:
                        continue
                    stu_rows += 1
                    chunk_rows += 1

                    if line in seen_lines:
                        duplicate_rows += 1
                    else:
                        seen_lines.add(line)

                    parts = line.split(",")
                    if len(parts) != 5:
                        malformed_rows += 1
                        continue

                    ts_s, sol_s, q_s, ans_s, el_s = parts

                    # Missing checks
                    for ci, val in enumerate(parts):
                        if val == "" or val.lower() in ("nan", "null", "none"):
                            missing_by_col[ci] += 1

                    # Timestamp
                    if ts_s:
                        try:
                            ts = int(ts_s)
                            if min_ts is None or ts < min_ts:
                                min_ts = ts
                            if max_ts is None or ts > max_ts:
                                max_ts = ts
                        except ValueError:
                            non_numeric_ts += 1

                    # Solving ID
                    if sol_s:
                        unique_solving_ids.add(sol_s)
                        user_solvings.add(sol_s)
                        if not sol_s.isdigit():
                            non_numeric_solving += 1

                    # Question ID
                    if q_s:
                        question_counts[q_s] += 1

                    # User Answer
                    if ans_s:
                        answer_counts[ans_s] += 1
                        if ans_s not in VALID_ANSWERS:
                            invalid_answers += 1

                    # Elapsed Time
                    if el_s:
                        try:
                            el = int(el_s)
                            if min_elapsed is None or el < min_elapsed:
                                min_elapsed = el
                            if max_elapsed is None or el > max_elapsed:
                                max_elapsed = el
                            if el < 0:
                                negative_elapsed += 1
                            elif el == 0:
                                zero_elapsed += 1
                            if (chunk_rows % 200) == 0:
                                sampled_elapsed.append(el)
                        except ValueError:
                            non_numeric_elapsed += 1

                student_row_counts.append(stu_rows)
                unique_user_solving_pairs += len(user_solvings)
        except Exception:
            malformed_rows += 1
            student_row_counts.append(0)

    return {
        "files": chunk_files,
        "rows": chunk_rows,
        "empty_files": empty_files,
        "bad_headers": bad_headers,
        "malformed_rows": malformed_rows,
        "duplicate_rows": duplicate_rows,
        "missing_by_col": missing_by_col,
        "invalid_answers": invalid_answers,
        "answer_counts": answer_counts,
        "negative_elapsed": negative_elapsed,
        "zero_elapsed": zero_elapsed,
        "non_numeric_ts": non_numeric_ts,
        "non_numeric_elapsed": non_numeric_elapsed,
        "non_numeric_solving": non_numeric_solving,
        "min_ts": min_ts,
        "max_ts": max_ts,
        "min_elapsed": min_elapsed,
        "max_elapsed": max_elapsed,
        "question_counts": question_counts,
        "unique_solving_ids": unique_solving_ids,
        "unique_user_solving_pairs": unique_user_solving_pairs,
        "student_row_counts": student_row_counts,
        "sampled_elapsed": sampled_elapsed,
    }


def _summarize_distribution(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def run_audit(project_root: Path, kt1_dir: Path, out_dir: Path, workers: int = 16) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Search for Contents metadata
    contents_files = find_contents_metadata(project_root)

    # 2. Scan KT1 directory entries
    all_files: list[str] = []
    non_matching_files: list[str] = []
    zero_byte_files: list[str] = []
    total_bytes = 0
    numeric_ids: set[int] = set()
    duplicate_student_ids = 0

    with os.scandir(kt1_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            sz = entry.stat().st_size
            total_bytes += sz
            if sz == 0:
                zero_byte_files.append(entry.name)
            m = FILENAME_RE.match(entry.name)
            if m:
                uid = int(m.group(1))
                if uid in numeric_ids:
                    duplicate_student_ids += 1
                numeric_ids.add(uid)
            else:
                non_matching_files.append(entry.name)
            all_files.append(entry.name)

    all_files.sort()
    n_files = len(all_files)
    print(f"[AUDIT] Found {n_files:,} files ({total_bytes / (1024**3):.3f} GB) in {kt1_dir}")
    print(f"[AUDIT] EdNet Contents metadata files found: {contents_files or 'NONE (MISSING)'}")

    # 3. Parallel full file audit
    chunk_size = 4000
    chunks = [(str(kt1_dir), all_files[i : i + chunk_size]) for i in range(0, n_files, chunk_size)]

    total_rows = 0
    empty_files: list[str] = []
    bad_headers: list[tuple[str, str]] = []
    malformed_rows = 0
    duplicate_rows = 0
    missing_by_col = [0, 0, 0, 0, 0]
    invalid_answers = 0
    answer_counts: Counter[str] = Counter()
    negative_elapsed = 0
    zero_elapsed = 0
    non_numeric_ts = 0
    non_numeric_elapsed = 0
    non_numeric_solving = 0
    min_ts: int | None = None
    max_ts: int | None = None
    min_elapsed: int | None = None
    max_elapsed: int | None = None
    question_counts: Counter[str] = Counter()
    unique_solving_ids: set[str] = set()
    unique_user_solving_pairs = 0
    student_row_counts: list[int] = []
    sampled_elapsed: list[int] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(_process_chunk, chunks), 1):
            total_rows += res["rows"]
            empty_files.extend(res["empty_files"])
            bad_headers.extend(res["bad_headers"])
            malformed_rows += res["malformed_rows"]
            duplicate_rows += res["duplicate_rows"]
            for ci in range(5):
                missing_by_col[ci] += res["missing_by_col"][ci]
            invalid_answers += res["invalid_answers"]
            answer_counts.update(res["answer_counts"])
            negative_elapsed += res["negative_elapsed"]
            zero_elapsed += res["zero_elapsed"]
            non_numeric_ts += res["non_numeric_ts"]
            non_numeric_elapsed += res["non_numeric_elapsed"]
            non_numeric_solving += res["non_numeric_solving"]
            if res["min_ts"] is not None and (min_ts is None or res["min_ts"] < min_ts):
                min_ts = res["min_ts"]
            if res["max_ts"] is not None and (max_ts is None or res["max_ts"] > max_ts):
                max_ts = res["max_ts"]
            if res["min_elapsed"] is not None and (min_elapsed is None or res["min_elapsed"] < min_elapsed):
                min_elapsed = res["min_elapsed"]
            if res["max_elapsed"] is not None and (max_elapsed is None or res["max_elapsed"] > max_elapsed):
                max_elapsed = res["max_elapsed"]
            question_counts.update(res["question_counts"])
            unique_solving_ids.update(res["unique_solving_ids"])
            unique_user_solving_pairs += res["unique_user_solving_pairs"]
            student_row_counts.extend(res["student_row_counts"])
            sampled_elapsed.extend(res["sampled_elapsed"])
            if idx % 25 == 0 or idx == len(chunks):
                print(f"  Processed {min(idx * chunk_size, n_files):,}/{n_files:,} files ({total_rows:,} rows) in {time.time()-t0:.1f}s")

    stu_arr = np.array(student_row_counts, dtype=np.int64)
    q_arr = np.array(list(question_counts.values()), dtype=np.int64)
    el_arr = np.array(sampled_elapsed, dtype=np.int64)

    # Save arrays for Phase 4 non-target EDA plots
    np.save(out_dir / "student_interaction_counts.npy", stu_arr)
    np.save(out_dir / "sampled_elapsed_ms.npy", el_arr)
    with open(out_dir / "question_attempt_counts.json", "w", encoding="utf-8") as f:
        json.dump(dict(question_counts.most_common()), f)

    cols = ["timestamp", "solving_id", "question_id", "user_answer", "elapsed_time"]
    summary = {
        "audit_completed_at": datetime.now(tz=timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "kt1_directory": str(kt1_dir),
        "contents_metadata_found": contents_files,
        "contents_metadata_missing_blocker": len(contents_files) == 0,
        "total_student_files": n_files,
        "unique_students": len(numeric_ids),
        "student_id_min": int(min(numeric_ids)) if numeric_ids else None,
        "student_id_max": int(max(numeric_ids)) if numeric_ids else None,
        "non_matching_filenames": non_matching_files[:20],
        "zero_byte_files": len(zero_byte_files),
        "empty_files_no_header": len(empty_files),
        "header_only_files": int(np.sum(stu_arr == 0)),
        "duplicate_student_files": duplicate_student_ids,
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / (1024 ** 3), 4),
        "total_interaction_records": total_rows,
        "unique_questions": len(question_counts),
        "unique_solving_ids_global": len(unique_solving_ids),
        "unique_user_solving_pairs": unique_user_solving_pairs,
        "unique_question_tags": "NOT AVAILABLE (questions.csv missing)",
        "schema_expected": EXPECTED_HEADER,
        "bad_header_count": len(bad_headers),
        "bad_headers_sample": bad_headers[:10],
        "malformed_rows": malformed_rows,
        "duplicate_rows_within_student_files": duplicate_rows,
        "missing_values_by_column": dict(zip(cols, missing_by_col)),
        "missing_values_total": int(sum(missing_by_col)),
        "invalid_answer_records_non_abcd": invalid_answers,
        "user_answer_distribution": dict(answer_counts.most_common()),
        "negative_elapsed_time_records": negative_elapsed,
        "zero_elapsed_time_records": zero_elapsed,
        "non_numeric_timestamp_records": non_numeric_ts,
        "non_numeric_elapsed_records": non_numeric_elapsed,
        "non_numeric_solving_id_records": non_numeric_solving,
        "timestamp_units": "Unix epoch milliseconds",
        "min_timestamp_ms": min_ts,
        "max_timestamp_ms": max_ts,
        "min_timestamp_utc": datetime.fromtimestamp(min_ts / 1000.0, tz=timezone.utc).isoformat() if min_ts else None,
        "max_timestamp_utc": datetime.fromtimestamp(max_ts / 1000.0, tz=timezone.utc).isoformat() if max_ts else None,
        "elapsed_time_units": "Milliseconds",
        "min_elapsed_ms": min_elapsed,
        "max_elapsed_ms": max_elapsed,
        "student_interactions_distribution": _summarize_distribution(stu_arr),
        "question_attempts_distribution": _summarize_distribution(q_arr),
        "sampled_elapsed_ms_distribution": _summarize_distribution(el_arr),
        "top_10_questions": question_counts.most_common(10),
        "correct_incorrect_distribution": "BLOCKED — EdNet Contents (questions.csv) is missing from workspace; correct_answer cannot be determined without fabrication.",
    }

    summary_path = out_dir / "kt1_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[AUDIT] Saved audit summary to {summary_path}")
    return summary


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Inspect and audit full EdNet-KT1 dataset.")
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--kt1-dir", type=Path, default=project_root / "KT1")
    parser.add_argument("--out-dir", type=Path, default=project_root / "ml_pipeline" / "results")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run_audit(args.project_root, args.kt1_dir, args.out_dir, workers=args.workers)


if __name__ == "__main__":
    main()
