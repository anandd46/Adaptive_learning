"""
Recommendation Scoring Engine — Phase 5.

Computes a single `recommendation_score` for a (student, topic) pair using a
transparent weighted linear formula.

TERMINOLOGY (strictly enforced — see Phase 4 design contract):
  model_probability    — raw softmax output from the ML classifier (Phase 4)
  recommendation_score — weighted composite score from this module [0, 1]
  confidence           — reserved for calibrated probability estimates (Phase 8+)
  priority             — integer rank (1 = highest urgency)

These four quantities are NEVER conflated here.

ENGINEERING NOTE:
  The weights below are configurable heuristic parameters.
  They are NOT empirically optimised or research-validated.
  Do not present them as research results.

Default weights (from Settings, can be overridden per-call):
  gap_score           0.25
  mastery_deficit     0.20
  accuracy_deficit    0.20
  prerequisite        0.15
  engagement          0.10
  ml_signal           0.10
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)


# ─── Scoring Weights ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ScoringWeights:
    """
    Configurable weights for the recommendation scoring formula.

    All weights are in [0, 1].  They need not sum to exactly 1.0 —
    the scorer normalises by total weight so any subset can be used.
    """
    gap_score: float = 0.25
    mastery_deficit: float = 0.20
    accuracy_deficit: float = 0.20
    prerequisite_readiness: float = 0.15
    engagement: float = 0.10
    ml_signal: float = 0.10

    def total(self) -> float:
        return (
            self.gap_score
            + self.mastery_deficit
            + self.accuracy_deficit
            + self.prerequisite_readiness
            + self.engagement
            + self.ml_signal
        )


def _settings_weights() -> ScoringWeights:
    """Return ScoringWeights populated from application Settings."""
    s = get_settings()
    return ScoringWeights(
        gap_score=s.rec_weight_gap_score,
        mastery_deficit=s.rec_weight_mastery_deficit,
        accuracy_deficit=s.rec_weight_accuracy_deficit,
        prerequisite_readiness=s.rec_weight_prereq_readiness,
        engagement=s.rec_weight_engagement,
        ml_signal=s.rec_weight_ml_confidence,
    )


# ─── Input Signal Container ──────────────────────────────────────────────────

@dataclass
class ScoringSignals:
    """
    Input signals for the recommendation scoring formula.

    All values must be in [0.0, 1.0].  Optional signals (e.g. ml_signal)
    default to None; their weight contribution is zeroed when absent.

    Fields:
        gap_score           — Phase 3 knowledge-gap score (0 = no gap, 1 = critical).
        mastery_score       — Current mastery [0, 1]; deficit = 1 - mastery_score.
        recent_accuracy     — Phase 2 recent accuracy [0, 1].
        prerequisite_score  — Fraction of prerequisites adequately mastered [0, 1].
                              Pass 1.0 if no prerequisites exist.
        engagement_score    — Phase 2 engagement score [0, 1].
        ml_signal           — Phase 4 model_probability for the highest-risk class
                              [0, 1], or None if no model exists.
    """
    gap_score: float = 0.0
    mastery_score: float = 0.0
    recent_accuracy: float = 0.0
    prerequisite_score: float = 1.0      # 1.0 = prerequisites met
    engagement_score: float = 0.5        # neutral default
    ml_signal: float | None = None       # None = model unavailable


# ─── Score Result ─────────────────────────────────────────────────────────────

@dataclass
class ScoringResult:
    """
    Output of compute_recommendation_score().

    Attributes:
        recommendation_score  — Weighted composite [0, 1]. Higher = more urgent.
        factor_contributions  — Per-factor raw contribution before normalisation.
        weights_used          — The ScoringWeights instance used.
        ml_available          — Whether the ML signal was used.
        clamped               — Whether the final score was clamped to [0, 1].
    """
    recommendation_score: float
    factor_contributions: dict[str, float]
    weights_used: ScoringWeights
    ml_available: bool
    clamped: bool = False


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp v to [lo, hi]."""
    return max(lo, min(hi, v))


def _safe(v: float | None, default: float = 0.0) -> float:
    """Return v clamped to [0, 1], or default if None / NaN / Inf."""
    if v is None or not math.isfinite(v):
        return default
    return _clamp(v)


# ─── Core Scoring Function ────────────────────────────────────────────────────

def compute_recommendation_score(
    signals: ScoringSignals,
    weights: ScoringWeights | None = None,
) -> ScoringResult:
    """
    Compute a recommendation_score for one (student, topic) pair.

    Formula (conceptual):

        score =
            w_gap   * gap_score
          + w_mastery * (1 - mastery_score)          [deficit]
          + w_accuracy * (1 - recent_accuracy)        [deficit]
          + w_prereq  * (1 - prerequisite_score)      [readiness gap]
          + w_engagement * (1 - engagement_score)     [low engagement → needs attention]
          + w_ml  * ml_signal                         [omitted if None]

        Normalised by the sum of active weights.

    IMPORTANT:
        This formula is an engineering heuristic.
        The weights are configurable defaults, NOT empirically optimised.

    Args:
        signals:  Input signals (all in [0, 1]).
        weights:  Override weights.  Defaults to application Settings values.

    Returns:
        ScoringResult
    """
    w = weights or _settings_weights()

    # ── Factor computation ─────────────────────────────────────────────────
    gap_contrib      = _safe(signals.gap_score)
    mastery_deficit  = 1.0 - _safe(signals.mastery_score, 0.0)
    accuracy_deficit = 1.0 - _safe(signals.recent_accuracy, 0.0)
    prereq_gap       = 1.0 - _safe(signals.prerequisite_score, 1.0)
    engagement_gap   = 1.0 - _safe(signals.engagement_score, 0.5)

    ml_available = signals.ml_signal is not None
    ml_contrib   = _safe(signals.ml_signal, 0.0) if ml_available else 0.0

    # ── Weighted sum ──────────────────────────────────────────────────────
    contributions = {
        "gap_score":           w.gap_score         * gap_contrib,
        "mastery_deficit":     w.mastery_deficit    * mastery_deficit,
        "accuracy_deficit":    w.accuracy_deficit   * accuracy_deficit,
        "prerequisite_gap":    w.prerequisite_readiness * prereq_gap,
        "engagement_gap":      w.engagement         * engagement_gap,
        "ml_signal":           w.ml_signal          * ml_contrib if ml_available else 0.0,
    }

    # Active weight denominator (drop ml weight when unavailable)
    active_weight = w.total() - (0.0 if ml_available else w.ml_signal)
    if active_weight <= 0.0:
        raw_score = 0.0
    else:
        raw_score = sum(contributions.values()) / active_weight

    clamped = raw_score < 0.0 or raw_score > 1.0
    final_score = round(_clamp(raw_score), 6)

    logger.debug(
        "Scored topic: score=%.4f gap=%.2f mastery=%.2f acc=%.2f prereq=%.2f engage=%.2f ml=%s",
        final_score,
        gap_contrib,
        signals.mastery_score,
        signals.recent_accuracy,
        signals.prerequisite_score,
        signals.engagement_score,
        f"{ml_contrib:.2f}" if ml_available else "N/A",
    )

    return ScoringResult(
        recommendation_score=final_score,
        factor_contributions=contributions,
        weights_used=w,
        ml_available=ml_available,
        clamped=clamped,
    )


# ─── Priority Mapping ─────────────────────────────────────────────────────────

def score_to_priority(score: float) -> int:
    """
    Map recommendation_score → integer priority.

    Priority is 1 (highest urgency) to 5 (lowest).  Used for display and
    study-plan ordering.  Thresholds are configurable engineering defaults.

    Args:
        score:  recommendation_score in [0, 1].

    Returns:
        Integer in [1, 5].
    """
    if score >= 0.80:
        return 1
    elif score >= 0.60:
        return 2
    elif score >= 0.40:
        return 3
    elif score >= 0.20:
        return 4
    else:
        return 5
