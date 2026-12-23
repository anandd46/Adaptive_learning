"""
Phase 8 — Rule-Based / Feature-Evidence Explainer.

Provides deterministic explanations derived directly from feature values and
the existing scoring/gap-detection formulas in Phases 3–5.

This explainer is ALWAYS available (no external dependencies).
It is used:
  - As primary explainer when SHAP/LIME are disabled or unavailable.
  - As a supplementary method alongside SHAP (HYBRID method).
  - For difficulty, learning-path, and study-plan explanations (no ML model needed).

IMPORTANT:
  - Explanations describe the system's rule logic — NOT learned feature importance.
  - They are clearly labeled ExplanationMethod.RULE_BASED or FEATURE_EVIDENCE.
  - Never labeled SHAP or LIME.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.explainability.base import ContributingFactor
from app.explainability.evidence import EvidenceType, ExplanationMethod

logger = logging.getLogger(__name__)


@dataclass
class RuleExplanation:
    """
    Result of a rule-based explanation.

    Attributes:
        method              — Always RULE_BASED or FEATURE_EVIDENCE.
        factors             — Contributing factors derived from actual values.
        summary             — Concise natural-language summary.
        decision_value      — The score/decision being explained.
        applicable_rules    — Which rule branches were triggered.
        disclaimer          — Limitation statement.
    """
    method: ExplanationMethod
    factors: list[ContributingFactor]
    summary: str
    decision_value: float
    applicable_rules: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Rule-based explanations describe the system's formula logic. "
        "They are not learned feature importance values. "
        "They do not establish causal relationships."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "decision_value": round(self.decision_value, 4),
            "factors": [f.to_dict() for f in self.factors],
            "applicable_rules": self.applicable_rules,
            "summary": self.summary,
            "disclaimer": self.disclaimer,
        }


class RuleExplainer:
    """
    Generates deterministic rule-based explanations from raw feature values.

    Can explain:
      - Knowledge gap detection (Phase 3 formula)
      - Recommendation scoring (Phase 5 formula)
      - Difficulty adaptation (Phase 5 rules)
      - Learning path placement (Phase 5 ordering)
      - Study plan item scheduling (Phase 5)
      - ML prediction features (without SHAP — FEATURE_EVIDENCE method)
    """

    # ─── Knowledge Gap ────────────────────────────────────────────────────────

    def explain_knowledge_gap(
        self,
        gap_score: float,
        severity: str,
        evidence: dict[str, float],
    ) -> RuleExplanation:
        """
        Explain a knowledge gap detection result using Phase 3 formula weights.

        Formula (from knowledge_gap/engine.py):
          gap_score = 0.4 * mastery_deficit
                    + 0.2 * accuracy_deficit
                    + 0.2 * retry_penalty
                    + 0.2 * prereq_penalty

        Args:
            gap_score:  The computed gap score [0, 1].
            severity:   Gap severity string.
            evidence:   The evidence dict stored in the KnowledgeGap DB record.

        Returns:
            RuleExplanation
        """
        mastery_deficit = evidence.get("mastery_deficit", 0.0)
        accuracy_deficit = evidence.get("accuracy_deficit", 0.0)
        retry_penalty = evidence.get("retry_penalty", 0.0)
        prereq_penalty = evidence.get("prereq_penalty", 0.0)
        mastery_score = evidence.get("mastery_score", 0.0)
        retry_rate = evidence.get("retry_rate", 0.0)
        accuracy_trend = evidence.get("accuracy_trend", 0.0)

        factors = []

        # Mastery deficit (weight 0.4)
        md_contrib = 0.4 * mastery_deficit
        factors.append(ContributingFactor(
            feature="mastery_deficit",
            display_name="Mastery Deficit",
            value=mastery_score,
            direction="negative" if mastery_deficit > 0 else "neutral",
            contribution=md_contrib,
            weight=0.4,
            normalized_value=mastery_deficit,
            description=(
                f"Mastery is {mastery_score:.0%}. "
                f"Deficit from target (70%) = {mastery_deficit:.0%}."
            ),
        ))

        # Accuracy deficit (weight 0.2)
        ad_contrib = 0.2 * accuracy_deficit
        factors.append(ContributingFactor(
            feature="accuracy_deficit",
            display_name="Accuracy Deficit",
            value=evidence.get("recent_accuracy", 1.0 - accuracy_deficit),
            direction="negative" if accuracy_deficit > 0 else "neutral",
            contribution=ad_contrib,
            weight=0.2,
            normalized_value=accuracy_deficit,
            description=(
                f"Declining accuracy trend ({accuracy_trend:+.3f}) "
                f"produced accuracy deficit of {accuracy_deficit:.2f}."
            ),
        ))

        # Retry penalty (weight 0.2)
        rp_contrib = 0.2 * retry_penalty
        factors.append(ContributingFactor(
            feature="retry_rate",
            display_name="Retry Rate",
            value=retry_rate,
            direction="negative" if retry_penalty > 0 else "neutral",
            contribution=rp_contrib,
            weight=0.2,
            normalized_value=retry_penalty,
            description=(
                f"Retry rate of {retry_rate:.0%} suggests repeated difficulty. "
                f"Penalty = {retry_penalty:.2f}."
            ),
        ))

        # Prerequisite penalty (weight 0.2)
        pp_contrib = 0.2 * prereq_penalty
        factors.append(ContributingFactor(
            feature="prerequisite_gap",
            display_name="Prerequisite Gap",
            value=1.0 - prereq_penalty,
            direction="negative" if prereq_penalty > 0 else "neutral",
            contribution=pp_contrib,
            weight=0.2,
            normalized_value=prereq_penalty,
            description=(
                f"Prerequisite mastery deficit = {prereq_penalty:.2f}. "
                f"{'Prerequisites not fully met.' if prereq_penalty > 0 else 'Prerequisites met.'}"
            ),
        ))

        # Build summary
        dominant = max(factors, key=lambda f: f.contribution)
        parts = []
        if mastery_deficit > 0.3:
            parts.append(f"low mastery ({mastery_score:.0%})")
        if accuracy_deficit > 0.2:
            parts.append("declining accuracy")
        if retry_penalty > 0.3:
            parts.append(f"high retry rate ({retry_rate:.0%})")
        if prereq_penalty > 0.2:
            parts.append("unmet prerequisites")
        if not parts:
            parts = ["multiple contributing signals"]

        summary = (
            f"A knowledge gap (severity: {severity}, score: {gap_score:.2f}) was detected "
            f"primarily due to {', '.join(parts)}."
        )

        return RuleExplanation(
            method=ExplanationMethod.RULE_BASED,
            factors=factors,
            summary=summary,
            decision_value=gap_score,
            applicable_rules=[
                "gap_score = 0.4*mastery_deficit + 0.2*accuracy_deficit + 0.2*retry_penalty + 0.2*prereq_penalty",
                f"threshold = 0.40 (score {gap_score:.2f} {'≥' if gap_score >= 0.40 else '<'} threshold)",
            ],
        )

    # ─── Recommendation Scoring ───────────────────────────────────────────────

    def explain_recommendation(
        self,
        recommendation_score: float,
        factor_contributions: dict[str, float],
        weights_used: Any,  # ScoringWeights
        signals: Any,       # ScoringSignals
        ml_available: bool,
    ) -> RuleExplanation:
        """
        Explain a recommendation score using Phase 5 scoring formula.

        Uses the exact factor_contributions dict already computed by
        compute_recommendation_score() — no re-computation.

        Args:
            recommendation_score:   Final composite score [0, 1].
            factor_contributions:   Dict of per-factor weighted contributions.
            weights_used:           ScoringWeights used in scoring.
            signals:                ScoringSignals input.
            ml_available:           Whether ML signal was used.

        Returns:
            RuleExplanation
        """
        factors = []

        def _add(feature, display, value, raw_contrib, weight, desc):
            direction = "positive" if raw_contrib > 0 else ("negative" if raw_contrib < 0 else "neutral")
            factors.append(ContributingFactor(
                feature=feature,
                display_name=display,
                value=value,
                direction=direction,
                contribution=round(raw_contrib, 6),
                weight=weight,
                description=desc,
            ))

        contrib = factor_contributions

        _add(
            "gap_score", "Knowledge Gap Score",
            signals.gap_score,
            contrib.get("gap_score", 0.0),
            weights_used.gap_score,
            f"Gap score {signals.gap_score:.2f} × weight {weights_used.gap_score}.",
        )
        _add(
            "mastery_deficit", "Mastery Deficit",
            signals.mastery_score,
            contrib.get("mastery_deficit", 0.0),
            weights_used.mastery_deficit,
            f"Mastery {signals.mastery_score:.2f} → deficit {1-signals.mastery_score:.2f} × weight {weights_used.mastery_deficit}.",
        )
        _add(
            "accuracy_deficit", "Accuracy Deficit",
            signals.recent_accuracy,
            contrib.get("accuracy_deficit", 0.0),
            weights_used.accuracy_deficit,
            f"Accuracy {signals.recent_accuracy:.2f} → deficit {1-signals.recent_accuracy:.2f} × weight {weights_used.accuracy_deficit}.",
        )
        _add(
            "prerequisite_gap", "Prerequisite Readiness Gap",
            signals.prerequisite_score,
            contrib.get("prerequisite_gap", 0.0),
            weights_used.prerequisite_readiness,
            f"Prereq score {signals.prerequisite_score:.2f} → gap {1-signals.prerequisite_score:.2f} × weight {weights_used.prerequisite_readiness}.",
        )
        _add(
            "engagement_gap", "Engagement Gap",
            signals.engagement_score,
            contrib.get("engagement_gap", 0.0),
            weights_used.engagement,
            f"Engagement {signals.engagement_score:.2f} → gap {1-signals.engagement_score:.2f} × weight {weights_used.engagement}.",
        )
        if ml_available:
            ml_sig = signals.ml_signal or 0.0
            _add(
                "ml_signal", "ML Risk Signal",
                ml_sig,
                contrib.get("ml_signal", 0.0),
                weights_used.ml_signal,
                f"ML model_probability {ml_sig:.2f} × weight {weights_used.ml_signal}.",
            )

        # Sort by contribution magnitude descending
        factors.sort(key=lambda f: abs(f.contribution), reverse=True)

        top_names = [f.display_name for f in factors[:3] if f.contribution > 0.01]
        summary = (
            f"Recommendation score {recommendation_score:.2f} is primarily driven by "
            + (", ".join(top_names) if top_names else "multiple signals") + "."
        )

        return RuleExplanation(
            method=ExplanationMethod.RULE_BASED,
            factors=factors,
            summary=summary,
            decision_value=recommendation_score,
            applicable_rules=[
                "score = weighted_sum(gap_score, mastery_deficit, accuracy_deficit, "
                "prerequisite_gap, engagement_gap[, ml_signal]) / active_weight",
                f"weights: gap={weights_used.gap_score}, mastery={weights_used.mastery_deficit}, "
                f"accuracy={weights_used.accuracy_deficit}, prereq={weights_used.prerequisite_readiness}, "
                f"engagement={weights_used.engagement}, ml={weights_used.ml_signal}",
            ],
        )

    # ─── Difficulty Adaptation ────────────────────────────────────────────────

    def explain_difficulty(
        self,
        context: Any,      # AdaptationContext
        result: Any,       # AdaptationResult
    ) -> RuleExplanation:
        """
        Explain a difficulty adaptation decision using Phase 5 rules.

        Uses AdaptationContext and AdaptationResult directly — no re-computation.

        Args:
            context:  AdaptationContext passed to adapt_difficulty().
            result:   AdaptationResult returned by adapt_difficulty().

        Returns:
            RuleExplanation
        """
        factors = []

        # Compute pressure components (mirror Phase 5 logic, no re-computation)
        mastery = max(0.0, min(1.0, context.mastery_score or 0.0))
        recent_acc = max(0.0, min(1.0, context.recent_accuracy or 0.0))
        avg_acc = max(0.0, min(1.0, context.average_accuracy or 0.0))
        retry = max(0.0, min(1.0, context.retry_rate or 0.0))

        severity_weights = {"none": 0.0, "low": 0.2, "medium": 0.4, "high": 0.7, "critical": 1.0}
        gap_w = severity_weights.get((context.gap_severity or "none").lower(), 0.0)

        pressure_components = {
            "mastery": 0.30 * (1.0 - mastery),
            "recent_accuracy": 0.25 * (1.0 - recent_acc),
            "average_accuracy": 0.20 * (1.0 - avg_acc),
            "retry_rate": 0.15 * retry,
            "gap_severity": 0.10 * gap_w,
        }

        for name, contrib in pressure_components.items():
            raw_value = {
                "mastery": mastery,
                "recent_accuracy": recent_acc,
                "average_accuracy": avg_acc,
                "retry_rate": retry,
                "gap_severity": gap_w,
            }[name]
            factors.append(ContributingFactor(
                feature=name,
                display_name=name.replace("_", " ").title(),
                value=raw_value,
                direction="negative" if contrib > 0.1 else "neutral",
                contribution=contrib,
                weight={
                    "mastery": 0.30, "recent_accuracy": 0.25,
                    "average_accuracy": 0.20, "retry_rate": 0.15, "gap_severity": 0.10,
                }[name],
                description=(
                    f"Contributes {contrib:.3f} to performance pressure."
                ),
            ))

        summary = (
            f"Difficulty {'changed' if result.changed else 'maintained'} "
            f"({result.current_difficulty} → {result.recommended_difficulty}). "
            f"Direction: {result.direction}. {result.reason}"
        )

        return RuleExplanation(
            method=ExplanationMethod.RULE_BASED,
            factors=factors,
            summary=summary,
            decision_value=float({"beginner": 0, "intermediate": 1, "advanced": 2}.get(result.recommended_difficulty, 0)),
            applicable_rules=[
                "pressure = 0.30*(1-mastery) + 0.25*(1-recent_acc) + 0.20*(1-avg_acc) + 0.15*retry + 0.10*gap_severity",
                f"decision: {result.reason}",
            ],
        )

    # ─── Learning Path Placement ──────────────────────────────────────────────

    def explain_learning_path_item(
        self,
        item: Any,  # LearningPathItem
    ) -> RuleExplanation:
        """
        Explain why a topic was placed at its position in the learning path.

        Uses the LearningPathItem directly — no re-computation.

        Args:
            item:  LearningPathItem from generate_learning_path().

        Returns:
            RuleExplanation
        """
        factors = [
            ContributingFactor(
                feature="recommendation_score",
                display_name="Recommendation Score",
                value=item.recommendation_score,
                direction="positive" if item.recommendation_score > 0.5 else "neutral",
                contribution=item.recommendation_score,
                description=f"Composite score {item.recommendation_score:.2f} drove placement.",
            ),
            ContributingFactor(
                feature="priority",
                display_name="Priority",
                value=float(item.priority),
                direction="positive" if item.priority <= 2 else "neutral",
                contribution=1.0 - (item.priority - 1) / 4.0,
                description=f"Priority {item.priority} (1=highest). Lower priority = earlier position.",
            ),
            ContributingFactor(
                feature="mastery_score",
                display_name="Mastery Score",
                value=item.mastery_score,
                direction="negative" if item.mastery_score < 0.5 else "positive",
                contribution=1.0 - item.mastery_score,
                description=f"Mastery {item.mastery_score:.0%}. Lower mastery → higher urgency.",
            ),
        ]

        summary = (
            f"'{item.topic_title}' at position {item.order_index + 1} in the learning path "
            f"(action: {item.action_type}, difficulty: {item.difficulty}). "
            f"Original reason: {item.reason}"
        )

        return RuleExplanation(
            method=ExplanationMethod.RULE_BASED,
            factors=factors,
            summary=summary,
            decision_value=float(item.order_index),
            applicable_rules=[
                "path ordering: priority ASC → score DESC → mastery_deficit DESC → topic_id ASC",
                f"action_type={item.action_type} inferred from mastery/gap_severity/prereq_score",
            ],
        )

    # ─── Study Plan Item ──────────────────────────────────────────────────────

    def explain_study_plan_item(
        self,
        item_data: dict,
        recommendation_score: float | None = None,
        gap_severity: str | None = None,
    ) -> RuleExplanation:
        """
        Explain why a topic was scheduled in the study plan.

        Args:
            item_data:           Study plan item dict (from StudyPlanSummary.items).
            recommendation_score: Score if available.
            gap_severity:        Gap severity if available.

        Returns:
            RuleExplanation
        """
        priority = item_data.get("priority", 5)
        duration = item_data.get("estimated_minutes", 20)
        action = item_data.get("action_type", "practice")

        factors = []

        if gap_severity:
            sev_weight = {"none": 0.0, "low": 0.2, "medium": 0.4, "high": 0.7, "critical": 1.0}
            gw = sev_weight.get(gap_severity.lower(), 0.0)
            factors.append(ContributingFactor(
                feature="gap_severity",
                display_name="Gap Severity",
                value=gw,
                direction="positive" if gw > 0.3 else "neutral",
                contribution=gw,
                description=f"Knowledge gap severity: {gap_severity}.",
            ))

        if recommendation_score is not None:
            factors.append(ContributingFactor(
                feature="recommendation_score",
                display_name="Recommendation Score",
                value=recommendation_score,
                direction="positive" if recommendation_score > 0.5 else "neutral",
                contribution=recommendation_score,
                description=f"Recommendation priority score: {recommendation_score:.2f}.",
            ))

        factors.append(ContributingFactor(
            feature="priority",
            display_name="Schedule Priority",
            value=float(priority),
            direction="positive" if priority <= 2 else "neutral",
            contribution=1.0 - (priority - 1) / 4.0,
            description=f"Priority {priority} (1=highest urgency).",
        ))

        topic_title = item_data.get("topic_title", "this topic")
        summary = (
            f"'{topic_title}' was scheduled in the study plan "
            f"(action: {action}, estimated {duration} min) "
            f"with priority {priority}"
            + (f" and gap severity '{gap_severity}'" if gap_severity else "")
            + "."
        )

        return RuleExplanation(
            method=ExplanationMethod.RULE_BASED,
            factors=factors,
            summary=summary,
            decision_value=float(priority),
            applicable_rules=[
                "study plan ordered by: gap severity, recommendation score, priority",
                f"action_type={action}",
                f"estimated_minutes={duration}",
            ],
        )

    # ─── Feature-Evidence Fallback for ML Predictions ────────────────────────

    def explain_prediction_feature_evidence(
        self,
        feature_values: dict[str, float],
        predicted_class: int,
        model_probability: float,
        model_name: str,
        model_version: str,
        task: str,
        top_n: int = 5,
    ) -> RuleExplanation:
        """
        Explain an ML prediction using raw feature values (no SHAP/LIME).

        Method is labeled FEATURE_EVIDENCE — never SHAP or LIME.

        Features are ranked by magnitude of deviation from a neutral midpoint (0.5).
        This is a heuristic proxy — not a learned feature importance.

        Args:
            feature_values:     Dict of feature name → value.
            predicted_class:    Predicted class label.
            model_probability:  Probability of predicted class.
            model_name:         Model name.
            model_version:      Model version.
            task:               Task identifier.
            top_n:              How many factors to include.

        Returns:
            RuleExplanation labeled FEATURE_EVIDENCE.
        """
        # Rank features by |value - 0.5| (deviation from neutral midpoint)
        ranked = sorted(
            feature_values.items(),
            key=lambda kv: abs(kv[1] - 0.5),
            reverse=True,
        )

        factors = []
        for name, val in ranked[:top_n]:
            deviation = val - 0.5
            direction: str = "positive" if deviation > 0 else ("negative" if deviation < 0 else "neutral")
            factors.append(ContributingFactor(
                feature=name,
                display_name=name.replace("_", " ").title(),
                value=val,
                direction=direction,
                contribution=round(deviation, 4),
                description=(
                    f"Feature value {val:.3f} deviates {deviation:+.3f} from midpoint. "
                    "Note: This is a feature-evidence heuristic, not a SHAP value."
                ),
            ))

        summary = (
            f"Model '{model_name}' (v{model_version}) predicted class {predicted_class} "
            f"with probability {model_probability:.3f} for task '{task}'. "
            f"The most notable features were: "
            + ", ".join(f[0] for f in ranked[:3]) + "."
        )

        return RuleExplanation(
            method=ExplanationMethod.FEATURE_EVIDENCE,
            factors=factors,
            summary=summary,
            decision_value=model_probability,
            applicable_rules=[
                f"model={model_name}, version={model_version}, task={task}",
                "feature ranking by |value - 0.5| (deviation from neutral midpoint)",
                "FEATURE_EVIDENCE method: not SHAP, not LIME — heuristic only",
            ],
            disclaimer=(
                "This explanation uses raw feature values as a proxy for importance. "
                "It is NOT a SHAP or LIME explanation. It does not describe learned "
                "feature weights. It does not establish causal relationships."
            ),
        )
