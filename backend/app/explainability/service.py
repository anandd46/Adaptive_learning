"""
Phase 8 — Explainability Service.

Central orchestration layer.  Coordinates:
  - SHAP explainer (when available and enabled)
  - Rule/Feature-evidence explainer (always available)
  - Evidence assembly
  - Confidence calculation
  - Optional LLM rephrasing (when enabled)

DESIGN INVARIANTS:
  - This service is READ-ONLY with respect to all Phase 1–7 decisions.
  - It never modifies mastery, gaps, predictions, scores, or learning paths.
  - SHAP is used only when shap is installed AND enabled in config.
  - LLM rephrasing is strictly optional, non-authoritative, and sanitized.
  - model_probability, recommendation_score, explanation_confidence, and
    evidence_strength are always kept separate in outputs.

LIMITATIONS (documented):
  - SHAP/LIME explain model behavior, not causal relationships.
  - Rule-based explanations describe formula logic, not learned importance.
  - LLM rephrasing improves readability but is not the authoritative explanation.
  - Feature-evidence explanations use deviation-from-midpoint heuristic.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.config import get_settings
from app.explainability.base import ContributingFactor, ExplanationType
from app.explainability.confidence import compute_explanation_confidence
from app.explainability.evidence import EvidenceType, ExplanationEvidence, ExplanationMethod
from app.explainability.explainers.rule_explainer import RuleExplainer
from app.explainability.explainers.shap_explainer import SHAPExplainer, shap_available

logger = logging.getLogger(__name__)

_rule_explainer = RuleExplainer()


# ─── Settings ─────────────────────────────────────────────────────────────────

def _shap_enabled() -> bool:
    s = get_settings()
    return getattr(s, "explainability_shap_enabled", True) and shap_available()


def _llm_rephrase_enabled() -> bool:
    s = get_settings()
    return getattr(s, "explainability_llm_rephrase_enabled", False)


def _top_features() -> int:
    s = get_settings()
    return getattr(s, "explainability_top_features", 5)


# ─── Knowledge Gap Explanation ────────────────────────────────────────────────

def explain_knowledge_gap(
    gap_score: float,
    severity: str,
    priority: int,
    evidence: dict[str, float],
    topic_name: str = "this topic",
) -> dict[str, Any]:
    """
    Explain a knowledge gap detection result.

    Uses Phase 3 formula weights to decompose the gap_score into per-factor
    contributions.  No SHAP is used (no ML model in Phase 3).

    Args:
        gap_score:    Phase 3 gap score [0, 1].
        severity:     Severity string (low/medium/high/critical).
        priority:     Integer priority (1=highest).
        evidence:     Evidence dict from KnowledgeGap.evidence_data.
        topic_name:   Topic display name for natural-language summary.

    Returns:
        Structured explanation dict.
    """
    rule_result = _rule_explainer.explain_knowledge_gap(
        gap_score=gap_score,
        severity=severity,
        evidence=evidence,
    )

    confidence = compute_explanation_confidence(rule_result.factors)

    # Build evidence objects
    evidence_list = [
        ExplanationEvidence(
            evidence_type=EvidenceType.KNOWLEDGE_GAP,
            source="Phase 3 KnowledgeGap Engine",
            feature="gap_score",
            value=gap_score,
            description=f"Computed gap score for {topic_name}.",
            timestamp=datetime.now(tz=timezone.utc),
        ),
        ExplanationEvidence(
            evidence_type=EvidenceType.MASTERY,
            source="Phase 2 StudentTopicMastery",
            feature="mastery_score",
            value=evidence.get("mastery_score", 0.0),
            description="Current mastery score from Phase 2.",
            timestamp=datetime.now(tz=timezone.utc),
        ),
    ]

    return {
        "explanation_type": ExplanationType.KNOWLEDGE_GAP.value,
        "topic": topic_name,
        "gap_score": round(gap_score, 4),
        "severity": severity,
        "priority": priority,
        "method": rule_result.method.value,
        "contributing_factors": [f.to_dict() for f in rule_result.factors],
        "applicable_rules": rule_result.applicable_rules,
        "evidence": [e.to_dict() for e in evidence_list],
        "confidence": confidence.to_dict(),
        "summary": rule_result.summary,
        "disclaimer": rule_result.disclaimer,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "explainer_version": "phase8_v1",
    }


# ─── Recommendation Explanation ───────────────────────────────────────────────

def explain_recommendation(
    recommendation_score: float,
    factor_contributions: dict[str, float],
    weights_used: Any,       # ScoringWeights
    signals: Any,            # ScoringSignals
    ml_available: bool,
    topic_name: str = "this topic",
    recommendation_id: str | None = None,
) -> dict[str, Any]:
    """
    Explain a recommendation score using Phase 5 scoring formula.

    Uses the already-computed factor_contributions from ScoringResult.
    Does NOT re-run the scoring formula.

    Args:
        recommendation_score:   Final composite score.
        factor_contributions:   From ScoringResult.factor_contributions.
        weights_used:           From ScoringResult.weights_used.
        signals:                ScoringSignals used.
        ml_available:           From ScoringResult.ml_available.
        topic_name:             Display name.
        recommendation_id:      Optional UUID string of the Recommendation record.

    Returns:
        Structured explanation dict.
    """
    rule_result = _rule_explainer.explain_recommendation(
        recommendation_score=recommendation_score,
        factor_contributions=factor_contributions,
        weights_used=weights_used,
        signals=signals,
        ml_available=ml_available,
    )

    confidence = compute_explanation_confidence(rule_result.factors)

    evidence_list = [
        ExplanationEvidence(
            evidence_type=EvidenceType.ADAPTIVE_ENGINE,
            source="Phase 5 Recommendation Scoring",
            feature="recommendation_score",
            value=recommendation_score,
            description="Weighted composite score from Phase 5 scoring engine.",
            timestamp=datetime.now(tz=timezone.utc),
        ),
    ]
    if ml_available and signals.ml_signal is not None:
        evidence_list.append(ExplanationEvidence(
            evidence_type=EvidenceType.ML_MODEL,
            source="Phase 4 ML Prediction",
            feature="ml_signal",
            value=signals.ml_signal,
            description=(
                "Phase 4 model_probability used as the ML signal in scoring. "
                "This is one component — NOT the sole determinant."
            ),
            timestamp=datetime.now(tz=timezone.utc),
        ))

    return {
        "explanation_type": ExplanationType.RECOMMENDATION.value,
        "topic": topic_name,
        "recommendation_id": recommendation_id,
        "recommendation_score": round(recommendation_score, 4),
        "method": rule_result.method.value,
        "contributing_factors": [f.to_dict() for f in rule_result.factors],
        "weights_used": {
            "gap_score": weights_used.gap_score,
            "mastery_deficit": weights_used.mastery_deficit,
            "accuracy_deficit": weights_used.accuracy_deficit,
            "prerequisite_readiness": weights_used.prerequisite_readiness,
            "engagement": weights_used.engagement,
            "ml_signal": weights_used.ml_signal,
        },
        "ml_signal_used": ml_available,
        "applicable_rules": rule_result.applicable_rules,
        "evidence": [e.to_dict() for e in evidence_list],
        "confidence": confidence.to_dict(),
        "summary": rule_result.summary,
        "disclaimer": rule_result.disclaimer,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "explainer_version": "phase8_v1",
    }


# ─── ML Prediction Explanation ────────────────────────────────────────────────

def explain_prediction(
    estimator: Any,
    feature_values: dict[str, float],
    feature_names: list[str],
    predicted_class: int,
    class_probabilities: dict[str, float],
    model_name: str,
    model_version: str,
    task: str,
) -> dict[str, Any]:
    """
    Explain an ML prediction using SHAP (if available/enabled) or
    feature-evidence fallback.

    Does NOT retrain the model.  Does NOT alter the prediction.

    Args:
        estimator:            Loaded sklearn estimator.
        feature_values:       Input feature dict.
        feature_names:        Canonical feature column names.
        predicted_class:      Model's predicted class.
        class_probabilities:  Dict of class → probability.
        model_name:           Model name string.
        model_version:        Model version string.
        task:                 Task identifier.

    Returns:
        Structured explanation dict.
    """
    model_probability = class_probabilities.get(str(predicted_class), 0.0)

    # ── SHAP path ─────────────────────────────────────────────────────────
    if _shap_enabled() and estimator is not None:
        try:
            import numpy as np
            shap_exp = SHAPExplainer(
                estimator=estimator,
                model_name=model_name,
                model_version=model_version,
                task=task,
                feature_names=feature_names,
            )
            shap_result = shap_exp.explain(
                feature_values=feature_values,
                predicted_class=predicted_class,
                model_probability=model_probability,
                top_n=_top_features(),
            )

            # Build confidence from top features as ContributingFactor list
            factors = []
            for fp in shap_result.top_positive_features + shap_result.top_negative_features:
                factors.append(ContributingFactor(
                    feature=fp["feature"],
                    display_name=fp["feature"].replace("_", " ").title(),
                    value=fp["value"],
                    direction=fp["direction"],
                    contribution=fp["shap_contribution"],
                ))
            confidence = compute_explanation_confidence(factors)

            evidence_list = [
                ExplanationEvidence(
                    evidence_type=EvidenceType.ML_MODEL,
                    source=f"Phase 4 {model_name}",
                    feature="model_prediction",
                    value=f"class={predicted_class} p={model_probability:.4f}",
                    description="SHAP explanation of the ML model prediction.",
                    timestamp=datetime.now(tz=timezone.utc),
                ).to_dict()
            ]

            return {
                "explanation_type": ExplanationType.PREDICTION.value,
                "model_name": model_name,
                "model_version": model_version,
                "task": task,
                "predicted_class": predicted_class,
                "model_probability": round(model_probability, 6),
                "class_probabilities": class_probabilities,
                "method": ExplanationMethod.SHAP.value,
                "base_value": round(shap_result.base_value, 6),
                "feature_names": shap_result.feature_names,
                "feature_values": [round(v, 4) for v in shap_result.feature_values],
                "shap_values": [round(v, 6) for v in shap_result.shap_values],
                "top_positive_features": shap_result.top_positive_features,
                "top_negative_features": shap_result.top_negative_features,
                "evidence": evidence_list,
                "confidence": confidence.to_dict(),
                "summary": (
                    f"Model '{model_name}' predicted class {predicted_class} "
                    f"with probability {model_probability:.3f}. "
                    f"Top influences: "
                    + ", ".join(fp["feature"] for fp in (shap_result.top_positive_features + shap_result.top_negative_features)[:3])
                    + "."
                ),
                "disclaimer": shap_result.disclaimer,
                "generated_at": datetime.now(tz=timezone.utc).isoformat(),
                "explainer_version": "phase8_v1",
            }

        except Exception as exc:
            logger.warning(
                "SHAP explanation failed for model=%s — falling back to feature evidence: %s",
                model_name,
                exc,
            )
            # Fall through to feature-evidence

    # ── Feature-evidence fallback ─────────────────────────────────────────
    rule_result = _rule_explainer.explain_prediction_feature_evidence(
        feature_values=feature_values,
        predicted_class=predicted_class,
        model_probability=model_probability,
        model_name=model_name,
        model_version=model_version,
        task=task,
        top_n=_top_features(),
    )

    confidence = compute_explanation_confidence(rule_result.factors)

    return {
        "explanation_type": ExplanationType.PREDICTION.value,
        "model_name": model_name,
        "model_version": model_version,
        "task": task,
        "predicted_class": predicted_class,
        "model_probability": round(model_probability, 6),
        "class_probabilities": class_probabilities,
        "method": rule_result.method.value,
        "feature_names": feature_names,
        "feature_values": {k: round(v, 4) for k, v in feature_values.items()},
        "contributing_factors": [f.to_dict() for f in rule_result.factors],
        "applicable_rules": rule_result.applicable_rules,
        "evidence": [
            ExplanationEvidence(
                evidence_type=EvidenceType.ML_MODEL,
                source=f"Phase 4 {model_name}",
                feature="model_prediction",
                value=f"class={predicted_class} p={model_probability:.4f}",
                description="Feature-evidence explanation (SHAP unavailable/disabled).",
                timestamp=datetime.now(tz=timezone.utc),
            ).to_dict()
        ],
        "confidence": confidence.to_dict(),
        "summary": rule_result.summary,
        "disclaimer": rule_result.disclaimer,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "explainer_version": "phase8_v1",
    }


# ─── Difficulty Explanation ───────────────────────────────────────────────────

def explain_difficulty(
    context: Any,   # AdaptationContext
    result: Any,    # AdaptationResult
) -> dict[str, Any]:
    """
    Explain a difficulty adaptation decision using Phase 5 rules.

    Args:
        context:  AdaptationContext passed to adapt_difficulty().
        result:   AdaptationResult returned by adapt_difficulty().

    Returns:
        Structured explanation dict.
    """
    rule_result = _rule_explainer.explain_difficulty(context, result)
    confidence = compute_explanation_confidence(rule_result.factors)

    return {
        "explanation_type": ExplanationType.DIFFICULTY.value,
        "current_difficulty": result.current_difficulty,
        "recommended_difficulty": result.recommended_difficulty,
        "changed": result.changed,
        "direction": result.direction,
        "method": rule_result.method.value,
        "contributing_factors": [f.to_dict() for f in rule_result.factors],
        "applicable_rules": rule_result.applicable_rules,
        "confidence": confidence.to_dict(),
        "summary": rule_result.summary,
        "disclaimer": rule_result.disclaimer,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "explainer_version": "phase8_v1",
    }


# ─── Learning Path Explanation ────────────────────────────────────────────────

def explain_learning_path_item(
    item: Any,   # LearningPathItem
) -> dict[str, Any]:
    """
    Explain why a topic is at a specific position in the learning path.

    Args:
        item:  LearningPathItem from generate_learning_path().

    Returns:
        Structured explanation dict.
    """
    rule_result = _rule_explainer.explain_learning_path_item(item)
    confidence = compute_explanation_confidence(rule_result.factors)

    return {
        "explanation_type": ExplanationType.LEARNING_PATH.value,
        "topic_id": str(item.topic_id),
        "topic_title": item.topic_title,
        "position": item.order_index + 1,
        "action_type": item.action_type,
        "difficulty": item.difficulty,
        "priority": item.priority,
        "recommendation_score": round(item.recommendation_score, 4),
        "mastery_score": round(item.mastery_score, 4),
        "method": rule_result.method.value,
        "contributing_factors": [f.to_dict() for f in rule_result.factors],
        "applicable_rules": rule_result.applicable_rules,
        "confidence": confidence.to_dict(),
        "summary": rule_result.summary,
        "disclaimer": rule_result.disclaimer,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "explainer_version": "phase8_v1",
    }


# ─── Study Plan Explanation ───────────────────────────────────────────────────

def explain_study_plan_item(
    item_data: dict,
    recommendation_score: float | None = None,
    gap_severity: str | None = None,
) -> dict[str, Any]:
    """
    Explain why a topic was scheduled in the study plan.

    Args:
        item_data:            Study plan item dict from StudyPlanSummary.items.
        recommendation_score: Score if available.
        gap_severity:         Gap severity if available.

    Returns:
        Structured explanation dict.
    """
    rule_result = _rule_explainer.explain_study_plan_item(
        item_data=item_data,
        recommendation_score=recommendation_score,
        gap_severity=gap_severity,
    )
    confidence = compute_explanation_confidence(rule_result.factors)

    return {
        "explanation_type": ExplanationType.STUDY_PLAN.value,
        "topic_id": item_data.get("topic_id"),
        "topic_title": item_data.get("topic_title", "Unknown"),
        "action_type": item_data.get("action_type"),
        "priority": item_data.get("priority"),
        "estimated_minutes": item_data.get("estimated_minutes"),
        "method": rule_result.method.value,
        "contributing_factors": [f.to_dict() for f in rule_result.factors],
        "applicable_rules": rule_result.applicable_rules,
        "confidence": confidence.to_dict(),
        "summary": rule_result.summary,
        "disclaimer": rule_result.disclaimer,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "explainer_version": "phase8_v1",
    }
