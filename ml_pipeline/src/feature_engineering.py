"""
Leakage-Safe Historical Feature Engineering for EdNet-KT1.

Cleanly separates:
  1. RAW_BEHAVIORAL_FEATURE_COLUMNS: strictly label-free historical/behavioral features
     computable from raw KT1 interactions WITHOUT answer keys.
  2. SUPERVISED_HISTORY_FEATURE_COLUMNS: historical correctness features
     (`previous_accuracy`, `recent_accuracy`, `consecutive_wrong`) that MUST only be
     computed when verified official `questions.csv` answer keys exist.

Every feature is snapshotted STRICTLY BEFORE the current interaction outcome is recorded.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


TARGET_COLUMN = "is_correct"
VALID_ANSWERS = {"a", "b", "c", "d"}

# Label-free behavioral features derivable strictly from raw KT1 logs
RAW_BEHAVIORAL_FEATURE_COLUMNS: list[str] = [
    "elapsed_time",
    "total_attempts",
    "average_response_time",
    "rolling_recent_response_time",
    "inter_attempt_gap_seconds",
    "question_attempt_number",
    "session_question_index",
]

# Label-dependent historical features (require verified questions.csv)
SUPERVISED_HISTORY_FEATURE_COLUMNS: list[str] = [
    "previous_accuracy",
    "recent_accuracy",
    "consecutive_wrong",
]

# Full supervised feature contract (used only when valid labels exist)
MODEL_FEATURE_COLUMNS: list[str] = [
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

# Full processed dataset schema (supervised mode)
PROCESSED_SCHEMA_COLUMNS: list[str] = [
    "user_id",
    "question_id",
    "solving_id",
    "timestamp",
    "timestamp_utc",
    "elapsed_time",
    "correct_answer",
    "user_answer",
    "is_correct",
    "question_tag",
    "toeic_part",
    "total_attempts",
    "previous_accuracy",
    "recent_accuracy",
    "average_response_time",
    "rolling_recent_response_time",
    "inter_attempt_gap_seconds",
    "consecutive_wrong",
    "question_attempt_number",
    "session_question_index",
]

RAW_PROCESSED_SCHEMA_COLUMNS: list[str] = [
    "user_id",
    "question_id",
    "solving_id",
    "timestamp",
    "elapsed_time",
    "total_attempts",
    "average_response_time",
    "rolling_recent_response_time",
    "inter_attempt_gap_seconds",
    "question_attempt_number",
    "session_question_index",
]

# Explicitly excluded fields and why
EXCLUDED_FEATURES: dict[str, str] = {
    "user_answer": "Current-interaction submission; reveals student choice before/at label time (leakage).",
    "correct_answer": "Ground-truth answer key for current item; direct target leakage.",
    "is_correct": "Target variable itself.",
    "user_id": "Student identifier; excluded from model inputs to prevent student memorization.",
    "solving_id": "Session/bundle sequence identifier; excluded to avoid sequence memorization.",
    "question_id": "High-cardinality item ID; excluded in generalizable tabular baseline.",
    "timestamp": "Raw epoch timestamp; excluded to prevent calendar-time leakage.",
}


@dataclass
class RawInteractionHistoryState:
    """Running causal label-free state for a single student across chronological rows."""

    recent_window: int = 10
    total_attempts: int = 0
    total_elapsed_ms: float = 0.0
    last_timestamp_ms: int | None = None
    last_solving_id: int | None = None
    session_question_index: int = 0

    def __post_init__(self) -> None:
        self._recent_rt: deque[float] = deque(maxlen=self.recent_window)
        self._question_attempts: dict[str, int] = {}

    def snapshot_before(self, timestamp_ms: int, solving_id: int, question_id: str) -> dict[str, float | int]:
        """Return label-free causal features strictly prior to current row."""
        avg_rt = (self.total_elapsed_ms / self.total_attempts) if self.total_attempts > 0 else 0.0
        rec_rt = (sum(self._recent_rt) / len(self._recent_rt)) if len(self._recent_rt) > 0 else 0.0
        if self.last_timestamp_ms is None:
            gap_sec = 0.0
        else:
            gap_sec = max(0.0, (timestamp_ms - self.last_timestamp_ms) / 1000.0)
        q_attempt_num = self._question_attempts.get(question_id, 0) + 1
        sess_idx = (self.session_question_index + 1) if (self.last_solving_id == solving_id) else 1
        return {
            "total_attempts": self.total_attempts,
            "average_response_time": round(avg_rt, 2),
            "rolling_recent_response_time": round(rec_rt, 2),
            "inter_attempt_gap_seconds": round(min(gap_sec, 86400.0), 3),
            "question_attempt_number": q_attempt_num,
            "session_question_index": sess_idx,
        }

    def update_after(self, timestamp_ms: int, solving_id: int, question_id: str, elapsed_time: float) -> None:
        """Advance label-free causal state after recording current interaction features."""
        self.total_attempts += 1
        self.total_elapsed_ms += float(elapsed_time)
        self._recent_rt.append(float(elapsed_time))
        self._question_attempts[question_id] = self._question_attempts.get(question_id, 0) + 1
        self.session_question_index = (self.session_question_index + 1) if (self.last_solving_id == solving_id) else 1
        self.last_timestamp_ms = timestamp_ms
        self.last_solving_id = solving_id


@dataclass
class StudentHistoryState:
    """Running causal supervised + behavioral state for a single student."""

    recent_window: int = 10
    total_attempts: int = 0
    total_correct: int = 0
    total_elapsed_ms: float = 0.0
    consecutive_wrong: int = 0

    def __post_init__(self) -> None:
        self._recent: deque[int] = deque(maxlen=self.recent_window)
        self._raw = RawInteractionHistoryState(recent_window=self.recent_window)

    def snapshot_features_before(
        self,
        question_id: str,
        timestamp_ms: int = 0,
        solving_id: int = 0,
    ) -> dict[str, float | int]:
        """Return all historical features strictly from PRIOR interactions (before update_after_answer)."""
        raw_feats = self._raw.snapshot_before(timestamp_ms, solving_id, question_id)
        prev_acc = (self.total_correct / self.total_attempts) if self.total_attempts > 0 else 0.0
        rec_acc = (sum(self._recent) / len(self._recent)) if len(self._recent) > 0 else 0.0
        return {
            **raw_feats,
            "previous_accuracy": round(prev_acc, 6),
            "recent_accuracy": round(rec_acc, 6),
            "consecutive_wrong": self.consecutive_wrong,
        }

    def update_after_answer(
        self,
        question_id: str,
        is_correct: int,
        elapsed_time: float,
        timestamp_ms: int = 0,
        solving_id: int = 0,
    ) -> None:
        """Update running supervised state AFTER recording current interaction features."""
        self.total_attempts += 1
        self.total_correct += int(is_correct)
        self.total_elapsed_ms += float(elapsed_time)
        self._recent.append(int(is_correct))
        if int(is_correct) == 1:
            self.consecutive_wrong = 0
        else:
            self.consecutive_wrong += 1
        self._raw.update_after(timestamp_ms, solving_id, question_id, elapsed_time)


def _clean_and_sort_raw_rows(
    rows: list[dict[str, Any]],
    max_elapsed_ms: int = 3_600_000,
    require_valid_answer: bool = True,
) -> tuple[list[tuple[int, int, int, str, str, int]], dict[str, int]]:
    """Validate types/ranges, deduplicate exact rows, and sort chronologically."""
    stats = {
        "raw_rows": len(rows),
        "dropped_missing_or_invalid": 0,
        "dropped_duplicate": 0,
        "dropped_missing_question_meta": 0,
        "kept_rows": 0,
    }
    seen: set[tuple[Any, ...]] = set()
    cleaned: list[tuple[int, int, int, str, str, int]] = []

    for idx, r in enumerate(rows):
        try:
            ts = int(r["timestamp"])
            sol = int(r["solving_id"])
            qid = str(r["question_id"]).strip()
            ans = str(r.get("user_answer", "") or "").strip().lower()
            el = int(r["elapsed_time"])
        except (KeyError, TypeError, ValueError):
            stats["dropped_missing_or_invalid"] += 1
            continue

        if ts <= 0 or not qid or el < 0 or el > max_elapsed_ms:
            stats["dropped_missing_or_invalid"] += 1
            continue
        if require_valid_answer and ans not in VALID_ANSWERS:
            stats["dropped_missing_or_invalid"] += 1
            continue

        key = (ts, sol, qid, ans, el)
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        cleaned.append((ts, sol, idx, qid, ans, el))

    # Chronological order: timestamp ASC, solving_id ASC, original row order ASC
    cleaned.sort(key=lambda x: (x[0], x[1], x[2]))
    return cleaned, stats


def build_raw_behavioral_rows(
    user_id: str,
    rows: list[dict[str, Any]],
    recent_window: int = 10,
    max_elapsed_ms: int = 3_600_000,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Build strictly label-free interaction-level historical features without answer keys.
    Does NOT calculate previous_accuracy, recent_accuracy, consecutive_wrong, or is_correct.
    """
    cleaned, stats = _clean_and_sort_raw_rows(rows, max_elapsed_ms=max_elapsed_ms, require_valid_answer=False)
    state = RawInteractionHistoryState(recent_window=recent_window)
    processed: list[dict[str, Any]] = []

    for ts, sol, _idx, qid, _ans, el in cleaned:
        hist = state.snapshot_before(ts, sol, qid)
        processed.append({
            "user_id": user_id,
            "question_id": qid,
            "solving_id": sol,
            "timestamp": ts,
            "elapsed_time": el,
            **hist,
        })
        state.update_after(ts, sol, qid, el)
        stats["kept_rows"] += 1

    return processed, stats


def build_student_feature_rows(
    user_id: str,
    rows: list[dict[str, Any]],
    question_meta: dict[str, dict[str, Any]],
    recent_window: int = 10,
    max_elapsed_ms: int = 3_600_000,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Sort one student's raw KT1 rows chronologically, join verified question metadata,
    compute causal historical features, and return (processed_rows, stats).
    """
    from datetime import datetime, timezone

    cleaned, stats = _clean_and_sort_raw_rows(rows, max_elapsed_ms=max_elapsed_ms, require_valid_answer=True)
    state = StudentHistoryState(recent_window=recent_window)
    processed: list[dict[str, Any]] = []

    for ts, sol, _idx, qid, ans, el in cleaned:
        meta = question_meta.get(qid)
        if not meta or not meta.get("correct_answer"):
            stats["dropped_missing_question_meta"] += 1
            continue

        correct_ans = str(meta["correct_answer"]).strip().lower()
        if correct_ans not in VALID_ANSWERS:
            stats["dropped_missing_question_meta"] += 1
            continue

        is_corr = 1 if ans == correct_ans else 0
        q_tag = str(meta.get("tags", ""))
        raw_part = meta.get("part")
        try:
            toeic_part = int(raw_part) if raw_part is not None and str(raw_part).strip() != "" else 0
        except (TypeError, ValueError):
            toeic_part = 0
        ts_utc = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).isoformat()

        hist = state.snapshot_features_before(qid, timestamp_ms=ts, solving_id=sol)
        row_payload = {
            "user_id": user_id,
            "question_id": qid,
            "solving_id": sol,
            "timestamp": ts,
            "timestamp_utc": ts_utc,
            "elapsed_time": el,
            "correct_answer": correct_ans,
            "user_answer": ans,
            "is_correct": is_corr,
            "question_tag": q_tag,
            "toeic_part": toeic_part,
            **hist,
        }
        processed.append({col: row_payload[col] for col in PROCESSED_SCHEMA_COLUMNS})

        state.update_after_answer(qid, is_corr, el, timestamp_ms=ts, solving_id=sol)
        stats["kept_rows"] += 1

    return processed, stats
