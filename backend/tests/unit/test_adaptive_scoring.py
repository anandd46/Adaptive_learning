"""
Unit tests for Phase 5 — Recommendation Scoring Engine.

Tests:
  - Correct weighted calculation
  - Score normalisation
  - Score bounds [0, 1]
  - Custom weights
  - Zero values
  - Maximum values
  - Missing ML signal
  - Missing engagement signal
  - Deterministic output
  - Priority mapping
"""
import math
import pytest

from app.adaptive.scoring import (
    ScoringSignals,
    ScoringWeights,
    ScoringResult,
    compute_recommendation_score,
    score_to_priority,
    _safe,
    _clamp,
)


# ─── _safe helper ─────────────────────────────────────────────────────────────

class TestSafeHelper:
    def test_none_returns_default(self):
        assert _safe(None) == 0.0

    def test_nan_returns_default(self):
        assert _safe(float("nan")) == 0.0

    def test_inf_returns_default(self):
        assert _safe(float("inf")) == 0.0

    def test_neg_inf_returns_default(self):
        assert _safe(float("-inf")) == 0.0

    def test_clamped_low(self):
        assert _safe(-0.5) == 0.0

    def test_clamped_high(self):
        assert _safe(1.5) == 1.0

    def test_valid_passthrough(self):
        assert _safe(0.42) == pytest.approx(0.42)


# ─── Basic scoring ────────────────────────────────────────────────────────────

class TestComputeRecommendationScore:
    def _make_weights(self) -> ScoringWeights:
        return ScoringWeights(
            gap_score=0.25,
            mastery_deficit=0.20,
            accuracy_deficit=0.20,
            prerequisite_readiness=0.15,
            engagement=0.10,
            ml_signal=0.10,
        )

    def test_returns_scoring_result(self):
        signals = ScoringSignals()
        result = compute_recommendation_score(signals)
        assert isinstance(result, ScoringResult)

    def test_score_is_in_bounds_zero_signals(self):
        """All zero signals → score should be in [0, 1]."""
        signals = ScoringSignals(
            gap_score=0.0,
            mastery_score=0.0,
            recent_accuracy=0.0,
            prerequisite_score=0.0,
            engagement_score=0.0,
            ml_signal=0.0,
        )
        result = compute_recommendation_score(signals, self._make_weights())
        assert 0.0 <= result.recommendation_score <= 1.0

    def test_score_is_in_bounds_max_signals(self):
        """Maximum signals → score must still be in [0, 1]."""
        signals = ScoringSignals(
            gap_score=1.0,
            mastery_score=0.0,
            recent_accuracy=0.0,
            prerequisite_score=0.0,
            engagement_score=0.0,
            ml_signal=1.0,
        )
        result = compute_recommendation_score(signals, self._make_weights())
        assert 0.0 <= result.recommendation_score <= 1.0

    def test_high_mastery_low_gap_yields_lower_score(self):
        low_signal = ScoringSignals(
            gap_score=0.0,
            mastery_score=0.95,
            recent_accuracy=0.95,
            prerequisite_score=1.0,
            engagement_score=0.9,
            ml_signal=0.0,
        )
        high_signal = ScoringSignals(
            gap_score=1.0,
            mastery_score=0.10,
            recent_accuracy=0.10,
            prerequisite_score=0.0,
            engagement_score=0.1,
            ml_signal=1.0,
        )
        w = self._make_weights()
        low_result = compute_recommendation_score(low_signal, w)
        high_result = compute_recommendation_score(high_signal, w)
        assert low_result.recommendation_score < high_result.recommendation_score

    def test_ml_signal_none_uses_rule_based_only(self):
        signals = ScoringSignals(
            gap_score=0.5,
            mastery_score=0.4,
            recent_accuracy=0.4,
            ml_signal=None,
        )
        result = compute_recommendation_score(signals, self._make_weights())
        assert result.ml_available is False
        assert 0.0 <= result.recommendation_score <= 1.0

    def test_ml_signal_provided_sets_ml_available(self):
        signals = ScoringSignals(ml_signal=0.7)
        result = compute_recommendation_score(signals, self._make_weights())
        assert result.ml_available is True

    def test_deterministic_same_inputs(self):
        signals = ScoringSignals(
            gap_score=0.6, mastery_score=0.3, recent_accuracy=0.4,
            prerequisite_score=0.7, engagement_score=0.5, ml_signal=0.8,
        )
        w = self._make_weights()
        r1 = compute_recommendation_score(signals, w)
        r2 = compute_recommendation_score(signals, w)
        assert r1.recommendation_score == r2.recommendation_score

    def test_custom_weights_applied(self):
        signals = ScoringSignals(
            gap_score=1.0, mastery_score=0.0, recent_accuracy=0.0,
            prerequisite_score=0.0, engagement_score=0.0, ml_signal=None,
        )
        # All weight on gap_score
        dominant_gap = ScoringWeights(
            gap_score=1.0, mastery_deficit=0.0, accuracy_deficit=0.0,
            prerequisite_readiness=0.0, engagement=0.0, ml_signal=0.0,
        )
        # All weight on mastery deficit
        dominant_mastery = ScoringWeights(
            gap_score=0.0, mastery_deficit=1.0, accuracy_deficit=0.0,
            prerequisite_readiness=0.0, engagement=0.0, ml_signal=0.0,
        )
        result_gap = compute_recommendation_score(signals, dominant_gap)
        result_mastery = compute_recommendation_score(signals, dominant_mastery)
        # gap_score=1.0 → gap dominant gives high score
        assert result_gap.recommendation_score > 0.8
        # mastery deficit = 1 - 0.0 = 1.0 → mastery dominant also high
        assert result_mastery.recommendation_score > 0.8

    def test_factor_contributions_present(self):
        signals = ScoringSignals(gap_score=0.5, mastery_score=0.5)
        result = compute_recommendation_score(signals)
        assert "gap_score" in result.factor_contributions
        assert "mastery_deficit" in result.factor_contributions

    def test_score_normalised_by_active_weights(self):
        """When ML is None, score should be normalised by sum of non-ML weights."""
        signals = ScoringSignals(
            gap_score=1.0,
            mastery_score=0.0,
            recent_accuracy=0.0,
            prerequisite_score=0.0,
            engagement_score=0.0,
            ml_signal=None,
        )
        w = ScoringWeights(
            gap_score=0.25, mastery_deficit=0.20, accuracy_deficit=0.20,
            prerequisite_readiness=0.15, engagement=0.10, ml_signal=0.10,
        )
        result = compute_recommendation_score(signals, w)
        # All deficits are max (1.0 for each), no ML.
        # Expected: (0.25*1 + 0.20*1 + 0.20*1 + 0.15*1 + 0.10*1) / (0.25+0.20+0.20+0.15+0.10) = 0.90/0.90 = 1.0
        assert result.recommendation_score == pytest.approx(1.0, abs=0.01)

    def test_engagement_gap_direction(self):
        """Low engagement → high engagement_gap → higher score."""
        low_eng = ScoringSignals(engagement_score=0.1, ml_signal=None)
        high_eng = ScoringSignals(engagement_score=0.9, ml_signal=None)
        w = ScoringWeights(
            gap_score=0.0, mastery_deficit=0.0, accuracy_deficit=0.0,
            prerequisite_readiness=0.0, engagement=1.0, ml_signal=0.0,
        )
        r_low = compute_recommendation_score(low_eng, w)
        r_high = compute_recommendation_score(high_eng, w)
        assert r_low.recommendation_score > r_high.recommendation_score


# ─── Priority mapping ─────────────────────────────────────────────────────────

class TestScoreToPriority:
    @pytest.mark.parametrize("score,expected", [
        (0.90, 1),
        (0.80, 1),
        (0.79, 2),
        (0.60, 2),
        (0.59, 3),
        (0.40, 3),
        (0.39, 4),
        (0.20, 4),
        (0.19, 5),
        (0.00, 5),
    ])
    def test_priority_mapping(self, score: float, expected: int):
        assert score_to_priority(score) == expected

    def test_priority_boundary_high(self):
        assert score_to_priority(1.0) == 1

    def test_priority_boundary_low(self):
        assert score_to_priority(0.0) == 5
