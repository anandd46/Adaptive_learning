"""
Unit tests — Phase 8 Explainability: Evidence Model.

Tests EvidenceType enum values, ExplanationMethod labels,
and ExplanationEvidence to_dict() serialization.
"""
import pytest
from datetime import datetime, timezone

from app.explainability.evidence import (
    EvidenceType,
    ExplanationEvidence,
    ExplanationMethod,
)


class TestEvidenceType:
    def test_all_values_defined(self):
        values = {e.value for e in EvidenceType}
        assert "ANALYTICS" in values
        assert "MASTERY" in values
        assert "KNOWLEDGE_GAP" in values
        assert "ML_MODEL" in values
        assert "ADAPTIVE_ENGINE" in values
        assert "LEARNING_PATH" in values
        assert "STUDY_PLAN" in values
        assert "RAG" in values

    def test_rag_is_separate_from_ml(self):
        # RAG must never equal ML_MODEL — they represent different concepts
        assert EvidenceType.RAG != EvidenceType.ML_MODEL

    def test_string_comparison(self):
        assert EvidenceType.MASTERY == "MASTERY"
        assert EvidenceType.ML_MODEL == "ML_MODEL"


class TestExplanationMethod:
    def test_all_methods_defined(self):
        methods = {m.value for m in ExplanationMethod}
        assert "SHAP" in methods
        assert "LIME" in methods
        assert "RULE_BASED" in methods
        assert "FEATURE_EVIDENCE" in methods
        assert "HYBRID" in methods

    def test_shap_not_equal_lime(self):
        assert ExplanationMethod.SHAP != ExplanationMethod.LIME

    def test_rule_not_equal_shap(self):
        assert ExplanationMethod.RULE_BASED != ExplanationMethod.SHAP


class TestExplanationEvidence:
    def test_to_dict_basic(self):
        ev = ExplanationEvidence(
            evidence_type=EvidenceType.MASTERY,
            source="Phase 2 StudentTopicMastery",
            feature="mastery_score",
            value=0.42,
            description="Current mastery score.",
        )
        d = ev.to_dict()
        assert d["evidence_type"] == "MASTERY"
        assert d["source"] == "Phase 2 StudentTopicMastery"
        assert d["feature"] == "mastery_score"
        assert d["value"] == 0.42
        assert d["description"] == "Current mastery score."
        assert d["timestamp"] is None

    def test_to_dict_with_timestamp(self):
        ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
        ev = ExplanationEvidence(
            evidence_type=EvidenceType.ML_MODEL,
            source="Phase 4",
            feature="predicted_class",
            value=1,
            description="Prediction.",
            timestamp=ts,
        )
        d = ev.to_dict()
        assert "2026-01-01" in d["timestamp"]

    def test_rag_evidence_type_can_be_created(self):
        # RAG evidence is valid for content grounding
        ev = ExplanationEvidence(
            evidence_type=EvidenceType.RAG,
            source="Phase 7 RAG",
            feature="citation",
            value="doc1.pdf",
            description="Educational content source — NOT ML evidence.",
        )
        assert ev.evidence_type == EvidenceType.RAG

    def test_string_value(self):
        ev = ExplanationEvidence(
            evidence_type=EvidenceType.ANALYTICS,
            source="Phase 2",
            feature="retry_rate",
            value="0.35",
            description="Retry rate string.",
        )
        assert ev.to_dict()["value"] == "0.35"
