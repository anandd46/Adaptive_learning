"""
Phase 8 — Explainability Base Types.

Shared data structures used across all explainability sub-modules.

DESIGN PRINCIPLES:
  - model_probability ≠ recommendation_score ≠ explanation_confidence ≠ evidence_strength
  - All contributions are derived from actual system values, never fabricated.
  - Causal language is explicitly forbidden; contributions describe model behavior only.
  - SHAP/LIME labels are only used when those tools actually generated the values.

TERMINOLOGY (strictly separate):
  ExplanationType      — What is being explained (gap, recommendation, prediction, ...)
  ExplanationMethod    — How the explanation was generated (SHAP, RULE_BASED, ...)
  ContributingFactor   — One signal contributing to a score/decision
  ExplanationEvidence  — Source data backing a factor
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal


# ─── Explanation Type ─────────────────────────────────────────────────────────

class ExplanationType(str, Enum):
    """What system decision is being explained."""
    KNOWLEDGE_GAP = "knowledge_gap"
    RECOMMENDATION = "recommendation"
    PREDICTION = "prediction"
    DIFFICULTY = "difficulty"
    LEARNING_PATH = "learning_path"
    STUDY_PLAN = "study_plan"


# ─── Contributing Factor ──────────────────────────────────────────────────────

@dataclass
class ContributingFactor:
    """
    One signal that contributed to a score or system decision.

    IMPORTANT: `contribution` is the numerical impact of this feature on the
    score (positive = pushed score up, negative = pushed it down).
    It describes model/formula behavior — NOT a causal relationship.

    Attributes:
        feature         — Machine-readable feature name (e.g. "mastery_score").
        display_name    — Human-readable label (e.g. "Mastery Score").
        value           — Actual value of the feature.
        direction       — "positive" (raises score) | "negative" (lowers score).
        contribution    — Signed numerical contribution [−1, 1].
        weight          — Weight applied in formula (None if not formula-based).
        normalized_value— Feature value after normalization (None if unavailable).
        description     — Short human-readable description of this factor.
    """
    feature: str
    display_name: str
    value: float
    direction: Literal["positive", "negative", "neutral"]
    contribution: float
    weight: float | None = None
    normalized_value: float | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "display_name": self.display_name,
            "value": round(self.value, 4),
            "direction": self.direction,
            "contribution": round(self.contribution, 4),
            "weight": round(self.weight, 4) if self.weight is not None else None,
            "normalized_value": round(self.normalized_value, 4) if self.normalized_value is not None else None,
            "description": self.description,
        }
