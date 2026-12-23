"""
Phase 8 — Explainability Service.

Public surface exports.
"""
from app.explainability.evidence import (
    EvidenceType,
    ExplanationEvidence,
    ExplanationMethod,
)
from app.explainability.confidence import (
    EvidenceStrength,
    ExplanationConfidence,
    compute_explanation_confidence,
)
from app.explainability.base import (
    ContributingFactor,
    ExplanationType,
)

__all__ = [
    # Evidence
    "EvidenceType",
    "ExplanationEvidence",
    "ExplanationMethod",
    # Confidence
    "EvidenceStrength",
    "ExplanationConfidence",
    "compute_explanation_confidence",
    # Base
    "ContributingFactor",
    "ExplanationType",
]
