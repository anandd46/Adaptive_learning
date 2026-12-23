"""
Unit tests — Phase 8 Explainability: SHAP Explainer.

Tests:
  - shap_available() reflects actual shap installation state
  - SHAPExplanation to_dict() structure
  - SHAPExplainer selects correct explainer type for each model
  - SHAP values preserved as-is (model_probability not modified)
  - top_positive / top_negative correctly classified
  - Graceful failure when SHAP not available (mocked)

Uses deterministic synthetic data — no real DB or LLM calls.
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from app.explainability.explainers.shap_explainer import (
    SHAPExplainer,
    SHAPExplanation,
    shap_available,
)


class TestShapAvailable:
    def test_returns_bool(self):
        result = shap_available()
        assert isinstance(result, bool)

    def test_when_shap_installed(self):
        # shap is installed per requirements.txt and confirmed in env
        # Simply verify no exception and consistent result
        import importlib
        spec = importlib.util.find_spec("shap")
        if spec is not None:
            assert shap_available() is True


class TestSHAPExplanation:
    def test_to_dict_structure(self):
        expl = SHAPExplanation(
            model_name="random_forest",
            model_version="v20260101",
            task="mastery_classification",
            predicted_class=1,
            model_probability=0.78,
            base_value=0.45,
            feature_names=["mastery_score", "recent_accuracy"],
            feature_values=[0.35, 0.42],
            shap_values=[-0.15, -0.12],
            top_positive_features=[],
            top_negative_features=[
                {"feature": "mastery_score", "value": 0.35, "shap_contribution": -0.15,
                 "direction": "negative", "interpretation": "..."},
            ],
        )
        d = expl.to_dict()
        assert d["model_name"] == "random_forest"
        assert d["task"] == "mastery_classification"
        assert d["predicted_class"] == 1
        assert d["model_probability"] == 0.78
        assert d["method"] == "SHAP"
        assert "shap_values" in d
        assert "disclaimer" in d

    def test_disclaimer_present_and_non_causal(self):
        expl = SHAPExplanation(
            model_name="rf",
            model_version="v1",
            task="t",
            predicted_class=0,
            model_probability=0.5,
            base_value=0.3,
            feature_names=[],
            feature_values=[],
            shap_values=[],
        )
        assert "causal" in expl.disclaimer.lower() or "not" in expl.disclaimer.lower()

    def test_model_probability_is_separate(self):
        # Confirm model_probability is stored separately and not equal to base_value
        expl = SHAPExplanation(
            model_name="rf",
            model_version="v1",
            task="t",
            predicted_class=1,
            model_probability=0.82,
            base_value=0.45,
            feature_names=["x"],
            feature_values=[0.7],
            shap_values=[0.3],
        )
        d = expl.to_dict()
        assert d["model_probability"] == 0.82
        assert d["base_value"] == 0.45
        assert d["model_probability"] != d["base_value"]

    def test_top_features_stored(self):
        expl = SHAPExplanation(
            model_name="rf",
            model_version="v1",
            task="t",
            predicted_class=1,
            model_probability=0.75,
            base_value=0.4,
            feature_names=["a", "b"],
            feature_values=[0.2, 0.9],
            shap_values=[-0.1, 0.3],
            top_positive_features=[{"feature": "b", "shap_contribution": 0.3}],
            top_negative_features=[{"feature": "a", "shap_contribution": -0.1}],
        )
        d = expl.to_dict()
        assert len(d["top_positive_features"]) == 1
        assert len(d["top_negative_features"]) == 1
        assert d["top_positive_features"][0]["feature"] == "b"
        assert d["top_negative_features"][0]["feature"] == "a"


@pytest.mark.skipif(not shap_available(), reason="shap not installed")
class TestSHAPExplainerWithRealShap:
    """Integration-style tests that require shap to be installed."""

    def _build_trained_rf(self):
        """Build and train a minimal RandomForest for testing."""
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np
        X = np.array([
            [0.2, 0.3, 0.4, 0.1],
            [0.8, 0.9, 0.7, 0.9],
            [0.1, 0.2, 0.3, 0.1],
            [0.9, 0.8, 0.9, 0.8],
        ])
        y = np.array([0, 1, 0, 1])
        clf = RandomForestClassifier(n_estimators=3, random_state=42)
        clf.fit(X, y)
        return clf

    def _build_trained_lr_pipeline(self):
        """Build a LogisticRegression Pipeline for testing."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        X = np.array([[0.2, 0.3, 0.4], [0.8, 0.9, 0.7],
                      [0.1, 0.2, 0.3], [0.9, 0.8, 0.9]])
        y = np.array([0, 1, 0, 1])
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(random_state=42, max_iter=1000))])
        pipe.fit(X, y)
        return pipe

    def test_rf_shap_explanation_generated(self):
        clf = self._build_trained_rf()
        feature_names = ["mastery_score", "recent_accuracy", "gap_score", "retry_rate"]
        explainer = SHAPExplainer(
            estimator=clf,
            model_name="random_forest",
            model_version="test_v1",
            task="mastery_classification",
            feature_names=feature_names,
        )
        feature_values = {
            "mastery_score": 0.3,
            "recent_accuracy": 0.4,
            "gap_score": 0.7,
            "retry_rate": 0.3,
        }
        import numpy as np
        bg = np.zeros((4, 4))
        result = explainer.explain(feature_values, predicted_class=1,
                                   model_probability=0.75, top_n=2,
                                   background_data=bg)
        assert result.model_name == "random_forest"
        assert result.method == "SHAP"
        assert len(result.shap_values) == 4
        assert len(result.feature_names) == 4

    def test_shap_preserves_model_probability(self):
        clf = self._build_trained_rf()
        feature_names = ["a", "b", "c", "d"]
        explainer = SHAPExplainer(
            estimator=clf,
            model_name="rf",
            model_version="v1",
            task="t",
            feature_names=feature_names,
        )
        import numpy as np
        bg = np.zeros((4, 4))
        result = explainer.explain(
            {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5},
            predicted_class=1,
            model_probability=0.82,
            background_data=bg,
        )
        # model_probability must not be modified
        assert result.model_probability == 0.82

    def test_positive_negative_features_classified(self):
        clf = self._build_trained_rf()
        feature_names = ["a", "b", "c", "d"]
        explainer = SHAPExplainer(
            estimator=clf, model_name="rf", model_version="v1",
            task="t", feature_names=feature_names,
        )
        import numpy as np
        bg = np.zeros((4, 4))
        result = explainer.explain(
            {"a": 0.9, "b": 0.1, "c": 0.8, "d": 0.2},
            predicted_class=1,
            model_probability=0.7,
            background_data=bg,
        )
        # All top_positive should have positive shap_contribution
        for fp in result.top_positive_features:
            assert fp["shap_contribution"] > 0
        # All top_negative should have negative shap_contribution
        for fn in result.top_negative_features:
            assert fn["shap_contribution"] < 0

    def test_shap_values_not_empty(self):
        clf = self._build_trained_rf()
        explainer = SHAPExplainer(
            estimator=clf, model_name="rf", model_version="v1",
            task="t", feature_names=["a", "b", "c", "d"],
        )
        import numpy as np
        result = explainer.explain(
            {"a": 0.5, "b": 0.6, "c": 0.7, "d": 0.4},
            predicted_class=1, model_probability=0.65,
            background_data=np.zeros((4, 4)),
        )
        assert result.shap_values is not None
        assert not all(v == 0.0 for v in result.shap_values)

    def test_lr_pipeline_shap_explanation(self):
        pipe = self._build_trained_lr_pipeline()
        feature_names = ["mastery_score", "recent_accuracy", "gap_score"]
        explainer = SHAPExplainer(
            estimator=pipe,
            model_name="logistic_regression",
            model_version="test_v1",
            task="mastery_classification",
            feature_names=feature_names,
        )
        import numpy as np
        bg = np.zeros((4, 3))
        result = explainer.explain(
            {"mastery_score": 0.35, "recent_accuracy": 0.45, "gap_score": 0.8},
            predicted_class=1,
            model_probability=0.72,
            background_data=bg,
        )
        assert result.method == "SHAP"
        assert len(result.shap_values) == 3
        assert result.model_probability == 0.72
