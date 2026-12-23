"""
Unit tests — Phase 8 Explainability Service.

Tests the service orchestration layer for:
  - Knowledge gap explanations
  - Recommendation explanations (using mock scoring objects)
  - Difficulty explanations
  - Study plan item explanations
  - Output schema consistency

All tests are unit-level — no DB, no LLM.
"""
import pytest
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from app.explainability import service as expl_service
from app.explainability.base import ExplanationType
from app.explainability.evidence import EvidenceType, ExplanationMethod


# ─── Mock Objects ────────────────────────────────────────────────────────────

@dataclass
class MockWeights:
    gap_score: float = 0.25
    mastery_deficit: float = 0.20
    accuracy_deficit: float = 0.20
    prerequisite_readiness: float = 0.15
    engagement: float = 0.10
    ml_signal: float = 0.10


@dataclass
class MockSignals:
    gap_score: float = 0.0
    mastery_score: float = 0.5
    recent_accuracy: float = 0.5
    prerequisite_score: float = 1.0
    engagement_score: float = 0.5
    ml_signal: float | None = None


@dataclass
class MockAdaptationContext:
    mastery_score: float = 0.3
    recent_accuracy: float = 0.4
    average_accuracy: float = 0.45
    retry_rate: float = 0.25
    gap_severity: str = "medium"
    current_difficulty: str = "beginner"


@dataclass
class MockAdaptationResult:
    recommended_difficulty: str = "beginner"
    current_difficulty: str = "beginner"
    changed: bool = False
    direction: str = "maintain"
    reason: str = "Maintaining current difficulty."


class MockScoringResult:
    def __init__(self, score, contributions, weights, signals, ml_available=False):
        self.recommendation_score = score
        self.factor_contributions = contributions
        self.weights_used = weights
        self.signals = signals
        self.ml_available = ml_available


# ─── Knowledge Gap Tests ──────────────────────────────────────────────────────

class TestServiceKnowledgeGap:
    def test_basic_explanation_structure(self):
        evidence = {
            "mastery_deficit": 0.55,
            "accuracy_deficit": 0.35,
            "retry_penalty": 0.40,
            "prereq_penalty": 0.10,
            "mastery_score": 0.30,
            "retry_rate": 0.28,
            "accuracy_trend": -0.12,
        }
        result = expl_service.explain_knowledge_gap(
            gap_score=0.72,
            severity="high",
            priority=1,
            evidence=evidence,
            topic_name="Binary Search",
        )
        assert result["explanation_type"] == ExplanationType.KNOWLEDGE_GAP.value
        assert result["gap_score"] == 0.72
        assert result["severity"] == "high"
        assert result["priority"] == 1
        assert result["topic"] == "Binary Search"
        assert "contributing_factors" in result
        assert "evidence" in result
        assert "confidence" in result
        assert "summary" in result
        assert "disclaimer" in result
        assert "generated_at" in result

    def test_method_is_rule_based(self):
        result = expl_service.explain_knowledge_gap(0.5, "medium", 2, {})
        assert result["method"] == ExplanationMethod.RULE_BASED.value

    def test_evidence_includes_mastery_and_gap(self):
        evidence = {"mastery_score": 0.3}
        result = expl_service.explain_knowledge_gap(0.6, "medium", 2, evidence)
        evidence_types = [e["evidence_type"] for e in result["evidence"]]
        assert EvidenceType.KNOWLEDGE_GAP.value in evidence_types
        assert EvidenceType.MASTERY.value in evidence_types

    def test_rag_not_in_evidence_for_gap(self):
        # RAG citations must NOT appear in ML/gap explanations
        result = expl_service.explain_knowledge_gap(0.5, "low", 3, {})
        evidence_types = [e["evidence_type"] for e in result["evidence"]]
        assert EvidenceType.RAG.value not in evidence_types

    def test_no_causal_claims_in_summary(self):
        result = expl_service.explain_knowledge_gap(0.8, "critical", 1, {})
        forbidden = ["causes", "caused", "because it causes", "directly leads"]
        summary_lower = result["summary"].lower()
        for phrase in forbidden:
            assert phrase not in summary_lower, f"Causal claim '{phrase}' found in summary"

    def test_contributing_factors_not_empty(self):
        evidence = {"mastery_deficit": 0.3, "accuracy_deficit": 0.2}
        result = expl_service.explain_knowledge_gap(0.5, "medium", 2, evidence)
        assert len(result["contributing_factors"]) == 4  # fixed by Phase 3 formula

    def test_confidence_structure(self):
        result = expl_service.explain_knowledge_gap(0.6, "medium", 2, {})
        conf = result["confidence"]
        assert "evidence_strength" in conf
        assert "signal_count" in conf
        assert "note" in conf
        # note must mention that this is not model probability
        assert "model probability" in conf["note"].lower() or "engineering" in conf["note"].lower()

    def test_explainer_version_present(self):
        result = expl_service.explain_knowledge_gap(0.5, "low", 3, {})
        assert "explainer_version" in result

    def test_generated_at_is_iso_string(self):
        result = expl_service.explain_knowledge_gap(0.5, "low", 3, {})
        # Should be parseable as ISO datetime
        datetime.fromisoformat(result["generated_at"])


# ─── Recommendation Tests ─────────────────────────────────────────────────────

class TestServiceRecommendation:
    def test_basic_explanation_structure(self):
        signals = MockSignals(gap_score=0.7, mastery_score=0.3, ml_signal=0.65)
        weights = MockWeights()
        contributions = {
            "gap_score": 0.175,
            "mastery_deficit": 0.14,
            "accuracy_deficit": 0.10,
            "prerequisite_gap": 0.0,
            "engagement_gap": 0.05,
            "ml_signal": 0.065,
        }
        result = expl_service.explain_recommendation(
            recommendation_score=0.75,
            factor_contributions=contributions,
            weights_used=weights,
            signals=signals,
            ml_available=True,
            topic_name="Recursion",
        )
        assert result["explanation_type"] == ExplanationType.RECOMMENDATION.value
        assert result["recommendation_score"] == 0.75
        assert result["topic"] == "Recursion"
        assert result["ml_signal_used"] is True
        assert "weights_used" in result
        assert "contributing_factors" in result

    def test_weights_exposed_correctly(self):
        signals = MockSignals()
        weights = MockWeights(gap_score=0.30)
        result = expl_service.explain_recommendation(
            recommendation_score=0.5,
            factor_contributions={},
            weights_used=weights,
            signals=signals,
            ml_available=False,
        )
        assert result["weights_used"]["gap_score"] == 0.30

    def test_ml_signal_not_in_evidence_if_unavailable(self):
        signals = MockSignals(ml_signal=None)
        result = expl_service.explain_recommendation(
            recommendation_score=0.4,
            factor_contributions={},
            weights_used=MockWeights(),
            signals=signals,
            ml_available=False,
        )
        assert result["ml_signal_used"] is False
        evidence_types = [e["evidence_type"] for e in result["evidence"]]
        assert EvidenceType.ML_MODEL.value not in evidence_types

    def test_recommendation_score_is_separate_from_confidence(self):
        signals = MockSignals(gap_score=0.8)
        result = expl_service.explain_recommendation(
            recommendation_score=0.78,
            factor_contributions={"gap_score": 0.20},
            weights_used=MockWeights(),
            signals=signals,
            ml_available=False,
        )
        # recommendation_score and confidence.evidence_strength are different
        assert result["recommendation_score"] == 0.78
        assert isinstance(result["confidence"]["evidence_strength"], str)
        assert result["confidence"]["evidence_strength"] != result["recommendation_score"]


# ─── Difficulty Tests ─────────────────────────────────────────────────────────

class TestServiceDifficulty:
    def test_basic_difficulty_explanation(self):
        ctx = MockAdaptationContext()
        res = MockAdaptationResult()
        result = expl_service.explain_difficulty(ctx, res)
        assert result["explanation_type"] == ExplanationType.DIFFICULTY.value
        assert result["current_difficulty"] == "beginner"
        assert result["recommended_difficulty"] == "beginner"
        assert result["changed"] is False
        assert "contributing_factors" in result
        assert "confidence" in result

    def test_changed_difficulty(self):
        ctx = MockAdaptationContext(mastery_score=0.85, recent_accuracy=0.9)
        res = MockAdaptationResult(
            recommended_difficulty="intermediate",
            current_difficulty="beginner",
            changed=True,
            direction="up",
            reason="High performance.",
        )
        result = expl_service.explain_difficulty(ctx, res)
        assert result["changed"] is True
        assert result["recommended_difficulty"] == "intermediate"


# ─── Study Plan Tests ─────────────────────────────────────────────────────────

class TestServiceStudyPlan:
    def test_basic_study_plan_explanation(self):
        item_data = {
            "topic_id": "uuid-123",
            "topic_title": "Dynamic Programming",
            "action_type": "remedial_content",
            "priority": 1,
            "estimated_minutes": 45,
        }
        result = expl_service.explain_study_plan_item(
            item_data=item_data,
            recommendation_score=0.85,
            gap_severity="high",
        )
        assert result["explanation_type"] == ExplanationType.STUDY_PLAN.value
        assert result["topic_title"] == "Dynamic Programming"
        assert result["estimated_minutes"] == 45

    def test_without_optional_params(self):
        result = expl_service.explain_study_plan_item({"topic_title": "Arrays"})
        assert result["explanation_type"] == ExplanationType.STUDY_PLAN.value


# ─── Terminology Separation Tests ─────────────────────────────────────────────

class TestTerminologySeparation:
    """Verify that different 'scores' and 'probabilities' are never conflated."""

    def test_confidence_is_not_model_probability(self):
        result = expl_service.explain_knowledge_gap(0.7, "high", 1, {})
        conf = result["confidence"]
        # confidence does not contain 'model_probability'
        assert "model_probability" not in conf

    def test_recommendation_score_is_not_probability(self):
        signals = MockSignals(gap_score=0.8)
        result = expl_service.explain_recommendation(
            recommendation_score=0.75,
            factor_contributions={},
            weights_used=MockWeights(),
            signals=signals,
            ml_available=False,
        )
        # recommendation_score exists; model_probability is absent (no ML)
        assert "recommendation_score" in result
        # No model_probability field should appear when ML not used
        assert "model_probability" not in result
