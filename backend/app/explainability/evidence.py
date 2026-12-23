"""
Phase 8 — Evidence Model.

Provides a typed, auditable evidence structure that every explanation must
carry. Evidence answers: WHERE did this value come from?

Evidence types correspond to Phase layers:
  ANALYTICS        — Phase 2 (performance features, engagement)
  MASTERY          — Phase 2 (StudentTopicMastery)
  KNOWLEDGE_GAP    — Phase 3 (KnowledgeGap engine)
  ML_MODEL         — Phase 4 (model prediction / SHAP value)
  ADAPTIVE_ENGINE  — Phase 5 (scoring/recommendation/difficulty)
  LEARNING_PATH    — Phase 5 (generated path ordering)
  STUDY_PLAN       — Phase 5 (study plan items)
  RAG              — Phase 7 (citation/retrieval) — NOT used for ML causality

ExplanationMethod tracks exactly how the explanation was generated.
  SHAP         — Only if SHAP actually computed the values.
  LIME         — Only if LIME actually computed the values.
  RULE_BASED   — Explicit rule logic (e.g. gap threshold, difficulty rule).
  FEATURE_EVIDENCE — Direct feature values without SHAP/LIME derivation.
  HYBRID       — Combination of the above.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class EvidenceType(str, Enum):
    ANALYTICS = "ANALYTICS"
    MASTERY = "MASTERY"
    KNOWLEDGE_GAP = "KNOWLEDGE_GAP"
    ML_MODEL = "ML_MODEL"
    ADAPTIVE_ENGINE = "ADAPTIVE_ENGINE"
    LEARNING_PATH = "LEARNING_PATH"
    STUDY_PLAN = "STUDY_PLAN"
    RAG = "RAG"
    # Phase 9: Graph evidence — SEPARATE from SHAP/LIME/RULE evidence.
    # Graph evidence documents structural relationships (prerequisites, dependencies).
    # It must NEVER be mixed with ML feature contributions.
    KNOWLEDGE_GRAPH = "KNOWLEDGE_GRAPH"


class ExplanationMethod(str, Enum):
    SHAP = "SHAP"
    LIME = "LIME"
    RULE_BASED = "RULE_BASED"
    FEATURE_EVIDENCE = "FEATURE_EVIDENCE"
    HYBRID = "HYBRID"


@dataclass
class ExplanationEvidence:
    """
    A single piece of evidence backing an explanation.

    IMPORTANT: RAG evidence (EvidenceType.RAG) is ONLY used to explain
    educational content grounding.  It must NEVER be used as evidence
    for ML feature contributions or adaptive decisions.

    Attributes:
        evidence_type   — Phase layer that produced this evidence.
        source          — Human-readable source label (e.g. "Phase 3 KnowledgeGap").
        feature         — Feature name this evidence relates to.
        value           — Actual value observed.
        description     — Explanation of what this evidence means.
        timestamp       — When this evidence was recorded (optional).
    """
    evidence_type: EvidenceType
    source: str
    feature: str
    value: Any
    description: str
    timestamp: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_type": self.evidence_type.value,
            "source": self.source,
            "feature": self.feature,
            "value": self.value,
            "description": self.description,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }
