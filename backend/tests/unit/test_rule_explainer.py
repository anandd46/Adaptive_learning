"""
Unit tests — Phase 8 Explainability: Rule Explainer.

Tests the deterministic rule-based explainer for:
  - Knowledge gap explanations (Phase 3 formula)
  - Recommendation explanations (Phase 5 formula)
  - Difficulty adaptation explanations (Phase 5 rules)
  - Learning path item explanations
  - Study plan item explanations
  - Feature-evidence fallback for ML predictions

All inputs are synthetic / deterministic — no DB required.
"""
import pytest
from dataclasses import dataclass
from typing import Literal

from app.explainability.evidence import ExplanationMethod
from app.explainability.explainers.rule_explainer import RuleExplainer


# ─── Helpers ─────────────────────────────────────────────────────────────────

@dataclass
class MockScoringWeights:
    gap_score: float = 0.25
    mastery_deficit: float = 0.20
    accuracy_deficit: float = 0.20
    prerequisite_readiness: float = 0.15
    engagement: float = 0.10
    ml_signal: float = 0.10


@dataclass
class MockScoringSignals:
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
    average_accuracy: float = 0.5
    retry_rate: float = 0.3
    gap_severity: str = "medium"
    current_difficulty: str = "beginner"
    ml_prediction_class: int | None = None


@dataclass
class MockAdaptationResult:
    recommended_difficulty: str = "beginner"
    current_difficulty: str = "beginner"
    changed: bool = False
    direction: str = "maintain"
    reason: str = "Maintaining current difficulty."


@dataclass
class MockLearningPathItem:
    order_index: int = 0
    topic_id: object = None
    topic_title: str = "Binary Search"
    action_type: str = "review_topic"
    difficulty: str = "intermediate"
    priority: int = 2
    recommendation_score: float = 0.72
    reason: str = "Active gap; low mastery"
    mastery_score: float = 0.38
    recommendation_id: object = None


@pytest.fixture
def explainer():
    return RuleExplainer()


# ─── Knowledge Gap Tests ──────────────────────────────────────────────────────

class TestRuleExplainerKnowledgeGap:
    def test_high_severity_gap_explanation(self, explainer):
        evidence = {
            "mastery_deficit": 0.6,
            "accuracy_deficit": 0.4,
            "retry_penalty": 0.5,
            "prereq_penalty": 0.2,
            "retry_rate": 0.35,
            "accuracy_trend": -0.15,
            "mastery_score": 0.28,
        }
        result = explainer.explain_knowledge_gap(0.76, "high", evidence)
        assert result.method == ExplanationMethod.RULE_BASED
        assert result.decision_value == 0.76
        assert len(result.factors) == 4
        assert "mastery_deficit" in [f.feature for f in result.factors]
        assert "retry_rate" in [f.feature for f in result.factors]
        assert "knowledge gap" in result.summary.lower()

    def test_medium_severity_gap(self, explainer):
        evidence = {
            "mastery_deficit": 0.3,
            "accuracy_deficit": 0.1,
            "retry_penalty": 0.2,
            "prereq_penalty": 0.0,
            "retry_rate": 0.15,
            "accuracy_trend": -0.05,
            "mastery_score": 0.49,
        }
        result = explainer.explain_knowledge_gap(0.55, "medium", evidence)
        assert result.method == ExplanationMethod.RULE_BASED
        assert "medium" in result.summary

    def test_zero_gap_score(self, explainer):
        evidence = {
            "mastery_deficit": 0.0,
            "accuracy_deficit": 0.0,
            "retry_penalty": 0.0,
            "prereq_penalty": 0.0,
            "retry_rate": 0.0,
            "accuracy_trend": 0.0,
            "mastery_score": 1.0,
        }
        result = explainer.explain_knowledge_gap(0.0, "none", evidence)
        assert result.decision_value == 0.0
        # All contributions should be zero
        for f in result.factors:
            assert f.contribution == 0.0

    def test_max_gap_score(self, explainer):
        evidence = {
            "mastery_deficit": 1.0,
            "accuracy_deficit": 1.0,
            "retry_penalty": 1.0,
            "prereq_penalty": 1.0,
            "retry_rate": 1.0,
            "accuracy_trend": -1.0,
            "mastery_score": 0.0,
        }
        result = explainer.explain_knowledge_gap(1.0, "critical", evidence)
        assert result.decision_value == 1.0
        total_contribution = sum(f.contribution for f in result.factors)
        assert abs(total_contribution - 1.0) < 0.001  # 0.4+0.2+0.2+0.2=1.0

    def test_formula_weights_sum_to_one(self, explainer):
        # Phase 3 formula: 0.4 + 0.2 + 0.2 + 0.2 = 1.0
        evidence = {
            "mastery_deficit": 1.0,
            "accuracy_deficit": 1.0,
            "retry_penalty": 1.0,
            "prereq_penalty": 1.0,
            "retry_rate": 1.0,
            "accuracy_trend": -1.0,
            "mastery_score": 0.0,
        }
        result = explainer.explain_knowledge_gap(1.0, "critical", evidence)
        weights = [f.weight for f in result.factors if f.weight is not None]
        assert abs(sum(weights) - 1.0) < 0.001

    def test_disclaimer_present(self, explainer):
        evidence = {"mastery_deficit": 0.3}
        result = explainer.explain_knowledge_gap(0.4, "low", evidence)
        assert result.disclaimer != ""
        assert "causal" in result.disclaimer.lower() or "rule" in result.disclaimer.lower()

    def test_applicable_rules_present(self, explainer):
        evidence = {"mastery_deficit": 0.3}
        result = explainer.explain_knowledge_gap(0.5, "low", evidence)
        assert len(result.applicable_rules) >= 1
        assert "gap_score" in result.applicable_rules[0]

    def test_missing_evidence_keys_handled_gracefully(self, explainer):
        # Missing most keys — should default to 0.0
        result = explainer.explain_knowledge_gap(0.42, "low", {})
        assert result is not None
        assert result.decision_value == 0.42


# ─── Recommendation Tests ─────────────────────────────────────────────────────

class TestRuleExplainerRecommendation:
    def test_basic_recommendation_explanation(self, explainer):
        signals = MockScoringSignals(
            gap_score=0.75,
            mastery_score=0.35,
            recent_accuracy=0.45,
            prerequisite_score=0.8,
            engagement_score=0.6,
            ml_signal=0.7,
        )
        weights = MockScoringWeights()
        # Build contributions as Phase 5 would
        contributions = {
            "gap_score": 0.25 * 0.75,
            "mastery_deficit": 0.20 * (1 - 0.35),
            "accuracy_deficit": 0.20 * (1 - 0.45),
            "prerequisite_gap": 0.15 * (1 - 0.8),
            "engagement_gap": 0.10 * (1 - 0.6),
            "ml_signal": 0.10 * 0.7,
        }

        result = explainer.explain_recommendation(
            recommendation_score=0.72,
            factor_contributions=contributions,
            weights_used=weights,
            signals=signals,
            ml_available=True,
        )

        assert result.method == ExplanationMethod.RULE_BASED
        assert len(result.factors) == 6  # 6 components with ml
        feature_names = [f.feature for f in result.factors]
        assert "gap_score" in feature_names
        assert "ml_signal" in feature_names

    def test_recommendation_without_ml_signal(self, explainer):
        signals = MockScoringSignals(ml_signal=None)
        contributions = {
            "gap_score": 0.1,
            "mastery_deficit": 0.08,
            "accuracy_deficit": 0.07,
            "prerequisite_gap": 0.0,
            "engagement_gap": 0.03,
        }
        result = explainer.explain_recommendation(
            recommendation_score=0.45,
            factor_contributions=contributions,
            weights_used=MockScoringWeights(),
            signals=signals,
            ml_available=False,
        )
        feature_names = [f.feature for f in result.factors]
        assert "ml_signal" not in feature_names

    def test_zero_gap_score(self, explainer):
        signals = MockScoringSignals(gap_score=0.0, mastery_score=0.9)
        contributions = {"gap_score": 0.0, "mastery_deficit": 0.02}
        result = explainer.explain_recommendation(
            recommendation_score=0.1,
            factor_contributions=contributions,
            weights_used=MockScoringWeights(),
            signals=signals,
            ml_available=False,
        )
        gap_factor = next(f for f in result.factors if f.feature == "gap_score")
        assert gap_factor.contribution == 0.0

    def test_max_gap_score(self, explainer):
        signals = MockScoringSignals(gap_score=1.0, mastery_score=0.0, recent_accuracy=0.0)
        contributions = {
            "gap_score": 0.25,
            "mastery_deficit": 0.20,
            "accuracy_deficit": 0.20,
        }
        result = explainer.explain_recommendation(
            recommendation_score=0.85,
            factor_contributions=contributions,
            weights_used=MockScoringWeights(),
            signals=signals,
            ml_available=False,
        )
        assert result.decision_value == 0.85

    def test_factors_sorted_by_magnitude(self, explainer):
        signals = MockScoringSignals(gap_score=0.9, mastery_score=0.1, ml_signal=None)
        contributions = {
            "gap_score": 0.225,       # largest
            "mastery_deficit": 0.18,
            "accuracy_deficit": 0.10,
            "prerequisite_gap": 0.05,
            "engagement_gap": 0.02,
        }
        result = explainer.explain_recommendation(
            recommendation_score=0.70,
            factor_contributions=contributions,
            weights_used=MockScoringWeights(),
            signals=signals,
            ml_available=False,
        )
        # First factor should have the largest contribution
        assert result.factors[0].contribution >= result.factors[1].contribution

    def test_summary_not_empty(self, explainer):
        signals = MockScoringSignals()
        result = explainer.explain_recommendation(
            recommendation_score=0.5,
            factor_contributions={},
            weights_used=MockScoringWeights(),
            signals=signals,
            ml_available=False,
        )
        assert result.summary != ""


# ─── Difficulty Tests ─────────────────────────────────────────────────────────

class TestRuleExplainerDifficulty:
    def test_maintain_difficulty(self, explainer):
        ctx = MockAdaptationContext()
        res = MockAdaptationResult()
        result = explainer.explain_difficulty(ctx, res)
        assert result.method == ExplanationMethod.RULE_BASED
        assert "maintain" in result.summary.lower() or "beginner" in result.summary.lower()
        assert len(result.factors) == 5  # 5 pressure components

    def test_step_up_difficulty(self, explainer):
        ctx = MockAdaptationContext(mastery_score=0.9, recent_accuracy=0.9, retry_rate=0.05)
        res = MockAdaptationResult(
            recommended_difficulty="intermediate",
            current_difficulty="beginner",
            changed=True,
            direction="up",
            reason="High mastery.",
        )
        result = explainer.explain_difficulty(ctx, res)
        assert "intermediate" in result.summary

    def test_all_pressure_components_present(self, explainer):
        ctx = MockAdaptationContext()
        res = MockAdaptationResult()
        result = explainer.explain_difficulty(ctx, res)
        features = [f.feature for f in result.factors]
        assert "mastery" in features
        assert "recent_accuracy" in features
        assert "retry_rate" in features
        assert "gap_severity" in features

    def test_applicable_rules_contain_formula(self, explainer):
        ctx = MockAdaptationContext()
        res = MockAdaptationResult()
        result = explainer.explain_difficulty(ctx, res)
        assert any("pressure" in r for r in result.applicable_rules)


# ─── Learning Path Tests ──────────────────────────────────────────────────────

class TestRuleExplainerLearningPath:
    def test_basic_item_explanation(self, explainer):
        import uuid
        item = MockLearningPathItem(topic_id=uuid.uuid4())
        result = explainer.explain_learning_path_item(item)
        assert result.method == ExplanationMethod.RULE_BASED
        assert "Binary Search" in result.summary
        assert any(f.feature == "recommendation_score" for f in result.factors)
        assert any(f.feature == "priority" for f in result.factors)
        assert any(f.feature == "mastery_score" for f in result.factors)

    def test_ordering_rules_in_applicable_rules(self, explainer):
        import uuid
        item = MockLearningPathItem(topic_id=uuid.uuid4())
        result = explainer.explain_learning_path_item(item)
        assert any("priority" in r.lower() for r in result.applicable_rules)

    def test_position_reflected_in_order_index(self, explainer):
        import uuid
        item = MockLearningPathItem(order_index=3, topic_id=uuid.uuid4())
        result = explainer.explain_learning_path_item(item)
        assert result.decision_value == 3.0


# ─── Study Plan Tests ─────────────────────────────────────────────────────────

class TestRuleExplainerStudyPlan:
    def test_basic_study_plan_explanation(self, explainer):
        item_data = {
            "topic_id": "abc-123",
            "topic_title": "Recursion",
            "action_type": "review_topic",
            "priority": 1,
            "estimated_minutes": 30,
        }
        result = explainer.explain_study_plan_item(
            item_data=item_data,
            recommendation_score=0.82,
            gap_severity="high",
        )
        assert result.method == ExplanationMethod.RULE_BASED
        assert "Recursion" in result.summary
        assert "30" in result.summary or "30" in str(result.applicable_rules)

    def test_without_optional_params(self, explainer):
        item_data = {"topic_title": "Sorting", "priority": 3}
        result = explainer.explain_study_plan_item(item_data=item_data)
        assert result.method == ExplanationMethod.RULE_BASED
        assert len(result.factors) >= 1


# ─── Feature Evidence Tests ───────────────────────────────────────────────────

class TestFeatureEvidenceFallback:
    def test_basic_feature_evidence(self, explainer):
        features = {
            "mastery_score": 0.3,
            "recent_accuracy": 0.4,
            "gap_score": 0.8,
            "retry_rate": 0.4,
            "engagement_score": 0.6,
        }
        result = explainer.explain_prediction_feature_evidence(
            feature_values=features,
            predicted_class=1,
            model_probability=0.75,
            model_name="random_forest",
            model_version="v1",
            task="mastery_classification",
            top_n=3,
        )
        assert result.method == ExplanationMethod.FEATURE_EVIDENCE
        assert len(result.factors) == 3
        assert result.decision_value == 0.75

    def test_method_labeled_feature_evidence_not_shap(self, explainer):
        result = explainer.explain_prediction_feature_evidence(
            feature_values={"a": 0.1, "b": 0.9},
            predicted_class=0,
            model_probability=0.6,
            model_name="logistic_regression",
            model_version="v2",
            task="learning_risk",
        )
        # Must NOT be labeled SHAP or LIME
        assert result.method != ExplanationMethod.SHAP
        assert result.method != ExplanationMethod.LIME
        assert result.method == ExplanationMethod.FEATURE_EVIDENCE

    def test_disclaimer_mentions_not_shap(self, explainer):
        result = explainer.explain_prediction_feature_evidence(
            feature_values={"x": 0.7},
            predicted_class=1,
            model_probability=0.8,
            model_name="random_forest",
            model_version="v1",
            task="mastery_classification",
        )
        assert "not shap" in result.disclaimer.lower() or "not a shap" in result.disclaimer.lower()

    def test_top_n_respected(self, explainer):
        features = {f"feat_{i}": float(i) / 10 for i in range(10)}
        result = explainer.explain_prediction_feature_evidence(
            feature_values=features,
            predicted_class=1,
            model_probability=0.7,
            model_name="rf",
            model_version="v1",
            task="mastery_classification",
            top_n=4,
        )
        assert len(result.factors) == 4
