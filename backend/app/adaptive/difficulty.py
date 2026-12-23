"""
Difficulty Adaptation Module — Phase 5.

Determines the appropriate difficulty level for a learning activity given
the student's current state.

Difficulty levels (matching existing DB column values):
  "beginner"     — low mastery, significant errors, needs foundational support
  "intermediate" — progressing, some errors, needs targeted practice
  "advanced"     — high mastery, consistent accuracy, ready for challenge

ENGINEERING NOTE:
  Thresholds are configurable defaults from application Settings.
  They are NOT empirically validated.
  Do not present them as research results.

Design choices:
  - Bounded step changes: never skip more than one level per call.
  - Current difficulty is always the anchor; changes are incremental.
  - Multiple signals are considered, not just a single threshold.
  - Deterministic: same inputs always produce the same output.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

from app.config import get_settings

logger = logging.getLogger(__name__)


# ─── Difficulty Level ─────────────────────────────────────────────────────────

DifficultyLevel = Literal["beginner", "intermediate", "advanced"]

DIFFICULTY_ORDER: list[DifficultyLevel] = ["beginner", "intermediate", "advanced"]
DIFFICULTY_INDEX: dict[str, int] = {d: i for i, d in enumerate(DIFFICULTY_ORDER)}


def _safe(v: float | None, default: float = 0.0) -> float:
    if v is None or not math.isfinite(v):
        return default
    return max(0.0, min(1.0, v))


# ─── Adaptation Input ─────────────────────────────────────────────────────────

@dataclass
class AdaptationContext:
    """
    Input context for difficulty adaptation.

    All float values in [0.0, 1.0] unless documented otherwise.

    Attributes:
        mastery_score        — Current mastery [0, 1].
        recent_accuracy      — Accuracy in most recent attempts [0, 1].
        average_accuracy     — Historical average accuracy [0, 1].
        retry_rate           — Fraction of answers that required a retry [0, 1].
        gap_severity         — Knowledge-gap severity: "none"|"low"|"medium"|"high"|"critical".
        current_difficulty   — Current difficulty level the student is working at.
        ml_prediction_class  — Optional Phase 4 mastery class label (0–4).
    """
    mastery_score: float = 0.0
    recent_accuracy: float = 0.0
    average_accuracy: float = 0.0
    retry_rate: float = 0.0
    gap_severity: str = "none"
    current_difficulty: DifficultyLevel = "beginner"
    ml_prediction_class: int | None = None


# ─── Adaptation Result ───────────────────────────────────────────────────────

@dataclass
class AdaptationResult:
    """
    Output from adapt_difficulty().

    Attributes:
        recommended_difficulty  — Recommended difficulty level.
        current_difficulty      — Input difficulty level.
        changed                 — Whether the level changed.
        direction               — "up" | "down" | "maintain".
        reason                  — Human-readable explanation.
    """
    recommended_difficulty: DifficultyLevel
    current_difficulty: DifficultyLevel
    changed: bool
    direction: Literal["up", "down", "maintain"]
    reason: str


# ─── Severity Mapping ────────────────────────────────────────────────────────

_SEVERITY_WEIGHT = {
    "none": 0.0,
    "low": 0.2,
    "medium": 0.4,
    "high": 0.7,
    "critical": 1.0,
}


def _severity_weight(severity: str) -> float:
    return _SEVERITY_WEIGHT.get(severity.lower(), 0.0)


# ─── Core Adaptation Function ─────────────────────────────────────────────────

def adapt_difficulty(
    context: AdaptationContext,
) -> AdaptationResult:
    """
    Determine the recommended difficulty level from a student's current state.

    Logic overview:
      1. Compute a "performance pressure" score [0, 1] from mastery, accuracy,
         retry rate and gap severity.
      2. Compare against thresholds from Settings.
      3. Apply bounded step change (max ±1 level).
      4. Return deterministic result with reason.

    Thresholds (from Settings, all configurable):
      mastery_beginner_threshold    = 0.35  (below → beginner)
      mastery_intermediate_threshold= 0.65  (below → intermediate)
      mastery_advanced_threshold    = 0.85  (above → advanced)

    Args:
        context:  AdaptationContext for the student.

    Returns:
        AdaptationResult with recommended_difficulty and reason.
    """
    s = get_settings()

    mastery       = _safe(context.mastery_score)
    recent_acc    = _safe(context.recent_accuracy)
    avg_acc       = _safe(context.average_accuracy)
    retry         = _safe(context.retry_rate)
    gap_w         = _severity_weight(context.gap_severity)
    current_idx   = DIFFICULTY_INDEX.get(context.current_difficulty, 0)

    # ── Performance pressure (0 = low → advance, 1 = high → regress) ──────
    # Weighted average of struggle signals.  Weights are heuristic defaults.
    pressure = (
        0.30 * (1.0 - mastery)
        + 0.25 * (1.0 - recent_acc)
        + 0.20 * (1.0 - avg_acc)
        + 0.15 * retry
        + 0.10 * gap_w
    )

    # Optional ML signal: if Phase 4 predicts low mastery class, add pressure
    if context.ml_prediction_class is not None:
        ml_pressure = 1.0 - (context.ml_prediction_class / 4.0)
        pressure = 0.80 * pressure + 0.20 * ml_pressure

    # ── Determine target level ────────────────────────────────────────────
    if mastery < s.mastery_beginner_threshold or pressure > 0.65:
        target_idx = 0            # beginner
        reason = (
            f"Mastery {mastery:.2f} and performance pressure {pressure:.2f} "
            f"indicate foundational content is needed."
        )
    elif mastery >= s.mastery_advanced_threshold and pressure < 0.25:
        target_idx = 2            # advanced
        reason = (
            f"Mastery {mastery:.2f} with low performance pressure {pressure:.2f} "
            f"— student is ready for advanced material."
        )
    elif mastery >= s.mastery_intermediate_threshold and pressure < 0.45:
        target_idx = 1            # intermediate
        reason = (
            f"Mastery {mastery:.2f} progressing; intermediate difficulty appropriate."
        )
    else:
        # Default: maintain current level (neither strong up nor down signal)
        target_idx = current_idx
        reason = (
            f"Mastery {mastery:.2f} and pressure {pressure:.2f}: "
            f"maintaining current difficulty."
        )

    # ── Bounded step change (max ±1 level) ───────────────────────────────
    if target_idx > current_idx + 1:
        target_idx = current_idx + 1
        reason += " (step-limited: only one level increase at a time)"
    elif target_idx < current_idx - 1:
        target_idx = current_idx - 1
        reason += " (step-limited: only one level decrease at a time)"

    target_idx = max(0, min(2, target_idx))
    recommended: DifficultyLevel = DIFFICULTY_ORDER[target_idx]
    changed = recommended != context.current_difficulty

    if target_idx > current_idx:
        direction: Literal["up", "down", "maintain"] = "up"
    elif target_idx < current_idx:
        direction = "down"
    else:
        direction = "maintain"

    logger.debug(
        "Difficulty: %s → %s (direction=%s, pressure=%.3f)",
        context.current_difficulty,
        recommended,
        direction,
        pressure,
    )

    return AdaptationResult(
        recommended_difficulty=recommended,
        current_difficulty=context.current_difficulty,
        changed=changed,
        direction=direction,
        reason=reason,
    )


# ─── Helpers ────────────────────────────────────────────────────────────────

def mastery_to_default_difficulty(mastery_score: float) -> DifficultyLevel:
    """
    Return a sensible starting difficulty based on mastery alone.
    Used when no current_difficulty baseline is available.
    """
    s = get_settings()
    if mastery_score >= s.mastery_advanced_threshold:
        return "advanced"
    elif mastery_score >= s.mastery_intermediate_threshold:
        return "intermediate"
    else:
        return "beginner"
