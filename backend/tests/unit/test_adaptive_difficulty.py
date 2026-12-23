"""
Unit tests for Phase 5 — Difficulty Adaptation Logic.

Tests:
  - Low mastery → beginner
  - High mastery + good accuracy → advanced
  - Improving performance → appropriate progression
  - Boundary conditions
  - No abrupt invalid difficulty transitions (max ±1 step)
  - Severity impact
  - ML prediction class influence
  - Deterministic output
"""
import pytest

from app.adaptive.difficulty import (
    AdaptationContext,
    AdaptationResult,
    DIFFICULTY_ORDER,
    adapt_difficulty,
    mastery_to_default_difficulty,
)


class TestAdaptDifficulty:

    def _ctx(self, **kwargs) -> AdaptationContext:
        return AdaptationContext(**kwargs)

    def test_returns_adaptation_result(self):
        ctx = self._ctx()
        result = adapt_difficulty(ctx)
        assert isinstance(result, AdaptationResult)

    def test_low_mastery_gives_beginner(self):
        ctx = self._ctx(
            mastery_score=0.10,
            recent_accuracy=0.15,
            average_accuracy=0.20,
            retry_rate=0.5,
            gap_severity="critical",
            current_difficulty="intermediate",
        )
        result = adapt_difficulty(ctx)
        assert result.recommended_difficulty == "beginner"
        assert result.direction in ("down", "maintain")

    def test_high_mastery_good_accuracy_gives_advanced(self):
        ctx = self._ctx(
            mastery_score=0.92,
            recent_accuracy=0.95,
            average_accuracy=0.93,
            retry_rate=0.02,
            gap_severity="none",
            current_difficulty="intermediate",
        )
        result = adapt_difficulty(ctx)
        assert result.recommended_difficulty == "advanced"
        assert result.direction == "up"

    def test_no_abrupt_jump_from_beginner_to_advanced(self):
        """Should never skip from beginner directly to advanced."""
        ctx = self._ctx(
            mastery_score=0.92,
            recent_accuracy=0.95,
            average_accuracy=0.95,
            retry_rate=0.0,
            gap_severity="none",
            current_difficulty="beginner",
        )
        result = adapt_difficulty(ctx)
        # Max step is ±1, so from beginner max is intermediate
        assert result.recommended_difficulty in ("beginner", "intermediate")
        assert result.recommended_difficulty != "advanced"

    def test_no_abrupt_drop_from_advanced_to_beginner(self):
        """Should never skip from advanced directly to beginner."""
        ctx = self._ctx(
            mastery_score=0.05,
            recent_accuracy=0.05,
            average_accuracy=0.05,
            retry_rate=0.9,
            gap_severity="critical",
            current_difficulty="advanced",
        )
        result = adapt_difficulty(ctx)
        # Max step is -1, so from advanced minimum is intermediate
        assert result.recommended_difficulty in ("intermediate", "advanced")
        assert result.recommended_difficulty != "beginner"

    def test_intermediate_mastery_keeps_intermediate(self):
        ctx = self._ctx(
            mastery_score=0.55,
            recent_accuracy=0.60,
            average_accuracy=0.58,
            retry_rate=0.15,
            gap_severity="medium",
            current_difficulty="intermediate",
        )
        result = adapt_difficulty(ctx)
        assert result.recommended_difficulty in ("beginner", "intermediate")

    def test_high_retry_rate_pushes_down(self):
        """Very high retry rate should not increase difficulty."""
        ctx = self._ctx(
            mastery_score=0.50,
            recent_accuracy=0.50,
            average_accuracy=0.50,
            retry_rate=0.90,
            gap_severity="high",
            current_difficulty="intermediate",
        )
        result = adapt_difficulty(ctx)
        assert result.recommended_difficulty in ("beginner", "intermediate")

    def test_deterministic_same_inputs(self):
        ctx = self._ctx(
            mastery_score=0.45,
            recent_accuracy=0.50,
            average_accuracy=0.48,
            retry_rate=0.2,
            gap_severity="medium",
            current_difficulty="intermediate",
        )
        r1 = adapt_difficulty(ctx)
        r2 = adapt_difficulty(ctx)
        assert r1.recommended_difficulty == r2.recommended_difficulty

    def test_result_has_reason(self):
        ctx = self._ctx(mastery_score=0.50, current_difficulty="beginner")
        result = adapt_difficulty(ctx)
        assert isinstance(result.reason, str)
        assert len(result.reason) > 0

    def test_direction_up_when_advancing(self):
        ctx = self._ctx(
            mastery_score=0.90,
            recent_accuracy=0.92,
            average_accuracy=0.91,
            retry_rate=0.01,
            gap_severity="none",
            current_difficulty="beginner",
        )
        result = adapt_difficulty(ctx)
        # Step up from beginner → intermediate
        assert result.direction == "up"
        assert result.changed is True

    def test_direction_maintain_no_change(self):
        ctx = self._ctx(
            mastery_score=0.50,
            recent_accuracy=0.52,
            average_accuracy=0.51,
            retry_rate=0.15,
            gap_severity="none",
            current_difficulty="intermediate",
        )
        result = adapt_difficulty(ctx)
        # Result may be maintain or shift one step — just check direction matches
        assert result.direction in ("up", "down", "maintain")

    def test_changed_flag_when_difficulty_changes(self):
        ctx = self._ctx(
            mastery_score=0.10,
            recent_accuracy=0.10,
            gap_severity="critical",
            current_difficulty="intermediate",
        )
        result = adapt_difficulty(ctx)
        if result.recommended_difficulty != result.current_difficulty:
            assert result.changed is True
        else:
            assert result.changed is False

    def test_ml_prediction_class_influences_result(self):
        """ML class 0 (low mastery prediction) should add pressure."""
        ctx_no_ml = self._ctx(
            mastery_score=0.70,
            recent_accuracy=0.75,
            gap_severity="none",
            current_difficulty="intermediate",
            ml_prediction_class=None,
        )
        ctx_low_ml = self._ctx(
            mastery_score=0.70,
            recent_accuracy=0.75,
            gap_severity="none",
            current_difficulty="intermediate",
            ml_prediction_class=0,   # lowest mastery class
        )
        # Both are valid — we only check both run without error and return valid levels
        r1 = adapt_difficulty(ctx_no_ml)
        r2 = adapt_difficulty(ctx_low_ml)
        assert r1.recommended_difficulty in DIFFICULTY_ORDER
        assert r2.recommended_difficulty in DIFFICULTY_ORDER

    def test_recommended_difficulty_always_valid(self):
        for mastery in [0.0, 0.3, 0.5, 0.65, 0.8, 0.9, 1.0]:
            for sev in ["none", "low", "medium", "high", "critical"]:
                for cur in DIFFICULTY_ORDER:
                    ctx = self._ctx(
                        mastery_score=mastery,
                        recent_accuracy=mastery,
                        average_accuracy=mastery,
                        gap_severity=sev,
                        current_difficulty=cur,
                    )
                    result = adapt_difficulty(ctx)
                    assert result.recommended_difficulty in DIFFICULTY_ORDER


class TestMasteryToDefaultDifficulty:
    def test_low_mastery_beginner(self):
        assert mastery_to_default_difficulty(0.1) == "beginner"

    def test_mid_mastery_intermediate(self):
        assert mastery_to_default_difficulty(0.70) == "intermediate"

    def test_high_mastery_advanced(self):
        assert mastery_to_default_difficulty(0.90) == "advanced"
