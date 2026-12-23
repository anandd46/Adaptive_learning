"""
Phase 8 — Explanation Confidence.

Keeps explanation confidence strictly SEPARATE from:
  - model_probability  (Phase 4 output)
  - recommendation_score (Phase 5 output)
  - evidence_strength  (this module)

Confidence here means: how reliable is the explanation itself?
This depends on how many signals are available and how consistent they are.

METHOD: Evidence-count and signal-consistency heuristic.
  HIGH    — multiple consistent signals, all from real data
  MEDIUM  — fewer signals or minor inconsistencies
  LOW     — very few signals, or conflicting directions

This is an engineering heuristic, NOT a statistically calibrated confidence.
Do not present it as a validated probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.explainability.base import ContributingFactor


class EvidenceStrength(str, Enum):
    """How much evidence backs the explanation."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass
class ExplanationConfidence:
    """
    Confidence in the explanation quality.

    Attributes:
        evidence_strength   — How strong/numerous the backing evidence is.
        signal_count        — Number of contributing signals considered.
        consistent_signals  — Number of signals pointing the same direction.
        method              — Description of how confidence was computed.
        note                — Mandatory disclaimer about what this means.
    """
    evidence_strength: EvidenceStrength
    signal_count: int
    consistent_signals: int
    method: str = "evidence_count_and_consistency_heuristic"
    note: str = (
        "This confidence score reflects the quality of the explanation, "
        "not the model probability or recommendation score. "
        "It is an engineering heuristic — not a statistically calibrated value."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_strength": self.evidence_strength.value,
            "signal_count": self.signal_count,
            "consistent_signals": self.consistent_signals,
            "method": self.method,
            "note": self.note,
        }


def compute_explanation_confidence(
    factors: list[ContributingFactor],
) -> ExplanationConfidence:
    """
    Compute explanation confidence from the list of contributing factors.

    Logic:
      - Count factors with actual (non-zero) contribution.
      - Count factors where direction and sign of contribution agree.
      - Map to EvidenceStrength by count thresholds.

    This is a deterministic heuristic — same factors always produce same result.
    It does NOT require SHAP or LIME.

    Args:
        factors: List of ContributingFactor objects.

    Returns:
        ExplanationConfidence
    """
    if not factors:
        return ExplanationConfidence(
            evidence_strength=EvidenceStrength.INSUFFICIENT,
            signal_count=0,
            consistent_signals=0,
        )

    signal_count = len(factors)

    # Count consistent signals (direction matches sign of contribution)
    consistent = 0
    for f in factors:
        if f.direction == "positive" and f.contribution > 0:
            consistent += 1
        elif f.direction == "negative" and f.contribution < 0:
            consistent += 1
        elif f.direction == "neutral" and abs(f.contribution) < 0.01:
            consistent += 1

    consistency_ratio = consistent / signal_count if signal_count > 0 else 0.0

    # Map to strength
    if signal_count >= 4 and consistency_ratio >= 0.75:
        strength = EvidenceStrength.HIGH
    elif signal_count >= 2 and consistency_ratio >= 0.5:
        strength = EvidenceStrength.MEDIUM
    elif signal_count >= 1:
        strength = EvidenceStrength.LOW
    else:
        strength = EvidenceStrength.INSUFFICIENT

    return ExplanationConfidence(
        evidence_strength=strength,
        signal_count=signal_count,
        consistent_signals=consistent,
    )
