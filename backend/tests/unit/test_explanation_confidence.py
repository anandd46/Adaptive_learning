"""
Unit tests — Phase 8 Explainability: Confidence Module.

Tests:
  - compute_explanation_confidence with various factor combinations
  - EvidenceStrength mapping (HIGH/MEDIUM/LOW/INSUFFICIENT)
  - Consistency calculation (direction vs contribution sign)
  - Empty factor list
"""
import pytest

from app.explainability.base import ContributingFactor
from app.explainability.confidence import (
    EvidenceStrength,
    ExplanationConfidence,
    compute_explanation_confidence,
)


def _make_factor(feature: str, direction: str, contribution: float) -> ContributingFactor:
    return ContributingFactor(
        feature=feature,
        display_name=feature,
        value=0.5,
        direction=direction,
        contribution=contribution,
    )


class TestComputeExplanationConfidence:
    def test_empty_factors_returns_insufficient(self):
        result = compute_explanation_confidence([])
        assert result.evidence_strength == EvidenceStrength.INSUFFICIENT
        assert result.signal_count == 0
        assert result.consistent_signals == 0

    def test_single_consistent_positive_returns_low(self):
        factors = [_make_factor("mastery", "positive", 0.3)]
        result = compute_explanation_confidence(factors)
        # 1 signal, 1 consistent → LOW
        assert result.evidence_strength == EvidenceStrength.LOW
        assert result.signal_count == 1
        assert result.consistent_signals == 1

    def test_four_consistent_returns_high(self):
        factors = [
            _make_factor("mastery", "negative", -0.3),
            _make_factor("accuracy", "negative", -0.2),
            _make_factor("retry", "negative", -0.15),
            _make_factor("gap", "positive", 0.25),
        ]
        result = compute_explanation_confidence(factors)
        # 4 signals, 4 consistent → HIGH
        assert result.evidence_strength == EvidenceStrength.HIGH
        assert result.signal_count == 4
        assert result.consistent_signals == 4

    def test_inconsistent_signals_lowers_strength(self):
        # direction says positive but contribution is negative
        factors = [
            _make_factor("mastery", "positive", -0.3),  # inconsistent
            _make_factor("accuracy", "negative", -0.2),  # consistent
        ]
        result = compute_explanation_confidence(factors)
        # 2 signals, 1 consistent → ratio 0.5 → MEDIUM
        assert result.evidence_strength == EvidenceStrength.MEDIUM
        assert result.consistent_signals == 1

    def test_neutral_near_zero_is_consistent(self):
        factors = [
            _make_factor("prereq", "neutral", 0.005),  # near zero, neutral direction
        ]
        result = compute_explanation_confidence(factors)
        assert result.consistent_signals == 1

    def test_confidence_note_always_present(self):
        result = compute_explanation_confidence([])
        assert len(result.note) > 0
        assert "model probability" in result.note.lower() or "engineering" in result.note.lower()

    def test_to_dict_structure(self):
        factors = [
            _make_factor("gap_score", "positive", 0.25),
            _make_factor("mastery", "negative", -0.15),
        ]
        result = compute_explanation_confidence(factors)
        d = result.to_dict()
        assert "evidence_strength" in d
        assert "signal_count" in d
        assert "consistent_signals" in d
        assert "method" in d
        assert "note" in d

    def test_method_is_documented(self):
        result = compute_explanation_confidence([])
        assert "heuristic" in result.method.lower()

    def test_model_probability_not_in_result(self):
        # Confirm the confidence object does NOT contain a model probability field
        factors = [_make_factor("x", "positive", 0.5)]
        result = compute_explanation_confidence(factors)
        d = result.to_dict()
        assert "model_probability" not in d
        assert "prediction_score" not in d
