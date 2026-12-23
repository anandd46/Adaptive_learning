"""
Phase 8 — SHAP Explainer.

Provides SHAP-based feature contribution explanations for Phase 4 ML models.

Supported models and their appropriate SHAP explainers:
  LogisticRegression (inside Pipeline) → LinearExplainer on the inner clf
  RandomForestClassifier               → TreeExplainer
  XGBClassifier                        → TreeExplainer

IMPORTANT DISCLAIMERS:
  - SHAP values describe how much each feature pushed the model output from
    the base value. They do NOT establish causal relationships.
  - Results labeled "SYNTHETIC / DEMO" when generated from synthetic data.
  - model_probability is preserved separately — never replaced by SHAP output.

DESIGN:
  - SHAP is imported lazily so the system runs without shap installed
    (falls back to RuleExplainer automatically via the service layer).
  - Explainer instances may be cached at the service level to avoid
    re-computation on every request.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ─── SHAP Availability ────────────────────────────────────────────────────────
try:
    import shap as _shap
    _SHAP_AVAILABLE = True
except ImportError:
    _shap = None  # type: ignore[assignment]
    _SHAP_AVAILABLE = False


def shap_available() -> bool:
    """Return True if SHAP is installed and importable."""
    return _SHAP_AVAILABLE


# ─── Result Object ────────────────────────────────────────────────────────────

@dataclass
class SHAPExplanation:
    """
    Result of a SHAP explanation run.

    Attributes:
        model_name          — Name of the model that was explained.
        model_version       — Version string from the model artifact.
        task                — Prediction task identifier.
        predicted_class     — Model's predicted class (unchanged).
        model_probability   — Probability of predicted class (unchanged).
        base_value          — SHAP expected value (base rate).
        feature_names       — Feature names in order.
        feature_values      — Actual feature values for this instance.
        shap_values         — SHAP contribution values per feature.
        top_positive_features — Top features that increased the prediction.
        top_negative_features — Top features that decreased the prediction.
        disclaimer          — Mandatory limitation statement.
        method              — Always "SHAP" when this object is returned.
    """
    model_name: str
    model_version: str
    task: str
    predicted_class: int
    model_probability: float
    base_value: float
    feature_names: list[str]
    feature_values: list[float]
    shap_values: list[float]
    top_positive_features: list[dict[str, Any]] = field(default_factory=list)
    top_negative_features: list[dict[str, Any]] = field(default_factory=list)
    method: str = "SHAP"
    disclaimer: str = (
        "SHAP values describe how features influenced the model output relative "
        "to the expected value. They do NOT establish causal relationships. "
        "Results on synthetic data are labeled SYNTHETIC / DEMO — "
        "NOT FOR RESEARCH CONCLUSIONS."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "task": self.task,
            "predicted_class": self.predicted_class,
            "model_probability": round(self.model_probability, 6),
            "base_value": round(self.base_value, 6),
            "feature_names": self.feature_names,
            "feature_values": [round(v, 4) for v in self.feature_values],
            "shap_values": [round(v, 6) for v in self.shap_values],
            "top_positive_features": self.top_positive_features,
            "top_negative_features": self.top_negative_features,
            "disclaimer": self.disclaimer,
        }


# ─── SHAP Explainer ──────────────────────────────────────────────────────────

class SHAPExplainer:
    """
    Generates SHAP-based feature contribution explanations for a trained model.

    Usage:
        explainer = SHAPExplainer(estimator, model_name, model_version,
                                   task, feature_names)
        result = explainer.explain(feature_values_dict, predicted_class,
                                    model_probability, top_n=5)

    The explainer selects the appropriate SHAP algorithm:
      - sklearn Pipeline with LogisticRegression → LinearExplainer on inner clf
      - RandomForestClassifier                   → TreeExplainer
      - XGBClassifier                            → TreeExplainer
      - Unknown / fallback                       → KernelExplainer (slow; warns)

    SHAP computation is on-demand — not called on every request automatically.
    """

    def __init__(
        self,
        estimator: Any,
        model_name: str,
        model_version: str,
        task: str,
        feature_names: list[str],
    ) -> None:
        self._estimator = estimator
        self.model_name = model_name
        self.model_version = model_version
        self.task = task
        self.feature_names = feature_names
        self._shap_explainer: Any = None   # lazy-initialized

    def is_available(self) -> bool:
        return _SHAP_AVAILABLE

    def _build_shap_explainer(self, X_background: np.ndarray) -> Any:
        """Build the appropriate SHAP explainer for the estimator type."""
        if not _SHAP_AVAILABLE:
            raise RuntimeError("shap package is not installed")

        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression

        try:
            from xgboost import XGBClassifier
            _xgb_cls: type | None = XGBClassifier
        except ImportError:
            _xgb_cls = None

        from sklearn.ensemble import RandomForestClassifier

        estimator = self._estimator

        # ── Unwrap sklearn Pipeline ───────────────────────────────────────
        inner = estimator
        scaler = None
        if isinstance(estimator, Pipeline):
            inner = estimator.named_steps.get("clf") or estimator[-1]
            if "scaler" in estimator.named_steps:
                scaler = estimator.named_steps["scaler"]

        # ── Select explainer ──────────────────────────────────────────────
        if isinstance(inner, LogisticRegression):
            # LinearExplainer needs the inner clf and scaled background
            if scaler is not None:
                X_scaled = scaler.transform(X_background)
            else:
                X_scaled = X_background

            # Use the inner clf directly with LinearExplainer
            shap_explainer = _shap.LinearExplainer(inner, X_scaled)
            self._uses_scaler = scaler
            self._uses_inner = True
            return shap_explainer

        elif isinstance(inner, RandomForestClassifier):
            shap_explainer = _shap.TreeExplainer(inner)
            self._uses_scaler = None
            self._uses_inner = False  # will call on inner directly
            return shap_explainer

        elif _xgb_cls and isinstance(inner, _xgb_cls):
            shap_explainer = _shap.TreeExplainer(inner)
            self._uses_scaler = None
            self._uses_inner = False
            return shap_explainer

        else:
            # Fallback: KernelExplainer (slow — warns user)
            logger.warning(
                "Unknown model type %s — using KernelExplainer (slow). "
                "Consider using a supported model type.",
                type(inner).__name__,
            )
            predict_fn = (
                lambda x: estimator.predict_proba(x)[:, 1]  # noqa: E731
            )
            shap_explainer = _shap.KernelExplainer(predict_fn, X_background[:50])
            self._uses_scaler = None
            self._uses_inner = False
            return shap_explainer

    def explain(
        self,
        feature_values: dict[str, float],
        predicted_class: int,
        model_probability: float,
        top_n: int = 5,
        background_data: np.ndarray | None = None,
    ) -> SHAPExplanation:
        """
        Generate a SHAP explanation for one prediction instance.

        Args:
            feature_values:   Dict mapping feature name → value (from prediction).
            predicted_class:  The model's predicted class (preserved, not altered).
            model_probability: Probability of the predicted class (preserved).
            top_n:            Max number of top positive/negative features to include.
            background_data:  Optional background dataset for reference.

        Returns:
            SHAPExplanation

        Raises:
            RuntimeError: If SHAP is not installed.
        """
        if not _SHAP_AVAILABLE:
            raise RuntimeError(
                "shap package is not installed. Install with: pip install shap"
            )

        import numpy as _np

        # ── Build input array ─────────────────────────────────────────────
        X = _np.array([[feature_values.get(col, 0.0) for col in self.feature_names]])

        if background_data is None:
            background_data = _np.zeros((1, len(self.feature_names)))

        # ── Use unified shap.Explainer (shap >= 0.40) ────────────────────
        # shap.Explainer auto-selects TreeExplainer / LinearExplainer /
        # KernelExplainer based on model type and returns a consistent
        # Explanation object regardless of shap version.
        try:
            shap_exp = _shap.Explainer(self._estimator, background_data)
            exp_obj = shap_exp(X)

            # exp_obj.values shape: (n_samples, n_features) for regression /
            #   binary clf, or (n_samples, n_features, n_classes) for multi-class
            vals = exp_obj.values  # ndarray

            # ── Extract base value ────────────────────────────────────────
            try:
                bv = exp_obj.base_values
                if bv is not None and hasattr(bv, "__len__"):
                    bv_arr = _np.array(bv).flatten()
                    if bv_arr.ndim == 0:
                        base_value = float(bv_arr)
                    elif bv_arr.size > 1:
                        base_value = float(bv_arr[min(1, bv_arr.size - 1)])
                    else:
                        base_value = float(bv_arr[0])
                else:
                    base_value = float(bv) if bv is not None else 0.0
            except Exception:
                base_value = 0.0

            # ── Extract per-feature SHAP values for predicted class ───────
            if vals.ndim == 3:
                # (n_samples, n_features, n_classes) — multi-class output
                ci = min(predicted_class, vals.shape[2] - 1)
                sv = vals[0, :, ci].tolist()
            elif vals.ndim == 2:
                if vals.shape[1] == len(self.feature_names):
                    # (n_samples, n_features) — standard binary / regression
                    sv = vals[0, :].tolist()
                else:
                    # May be (n_samples, n_classes) — take class column
                    ci = min(predicted_class, vals.shape[1] - 1)
                    sv = [float(vals[0, ci])] * len(self.feature_names)
            elif vals.ndim == 1:
                if vals.shape[0] == len(self.feature_names):
                    sv = vals.tolist()
                else:
                    sv = [0.0] * len(self.feature_names)
            else:
                sv = [0.0] * len(self.feature_names)

        except Exception as exc:
            # Fall back to legacy shap_values() if unified Explainer fails
            logger.warning("shap.Explainer failed (%s); falling back to legacy API", exc)
            try:
                if self._shap_explainer is None:
                    self._shap_explainer = self._build_shap_explainer(background_data)

                from sklearn.pipeline import Pipeline
                X_input = X
                uses_scaler = getattr(self, "_uses_scaler", None)
                if uses_scaler is not None:
                    X_input = uses_scaler.transform(X)

                raw_shap = self._shap_explainer.shap_values(X_input)

                # ── Extract base value (legacy) ───────────────────────────
                try:
                    ev = self._shap_explainer.expected_value
                    if hasattr(ev, "__len__") and not isinstance(ev, str):
                        ev_arr = list(ev)
                        base_value = float(ev_arr[min(1, len(ev_arr) - 1)])
                    else:
                        base_value = float(ev)
                except Exception:
                    base_value = 0.0

                # ── Flatten raw_shap (legacy inconsistent shapes) ─────────
                n_feat = len(self.feature_names)
                if isinstance(raw_shap, _np.ndarray):
                    arr = raw_shap
                    if arr.ndim == 3:
                        ci = min(predicted_class, arr.shape[0] - 1)
                        sv = arr[ci, 0, :].tolist()
                    elif arr.ndim == 2 and arr.shape[1] == n_feat:
                        sv = arr[0, :].tolist()
                    else:
                        sv = arr.flatten().tolist()[:n_feat]
                elif isinstance(raw_shap, list):
                    if len(raw_shap) > 1 and isinstance(raw_shap[0], _np.ndarray):
                        ci = min(predicted_class, len(raw_shap) - 1)
                        arr = raw_shap[ci]
                        sv = (arr[0, :] if arr.ndim == 2 else arr).tolist()
                    else:
                        sv = [0.0] * n_feat
                else:
                    sv = [0.0] * n_feat

            except Exception as exc2:
                logger.error("Legacy SHAP also failed: %s", exc2)
                sv = [0.0] * len(self.feature_names)
                base_value = 0.0

        # Ensure sv is a flat list of exactly n_features floats
        sv = [float(v) if not isinstance(v, (list, _np.ndarray)) else 0.0 for v in sv]
        if len(sv) < len(self.feature_names):
            sv = sv + [0.0] * (len(self.feature_names) - len(sv))
        elif len(sv) > len(self.feature_names):
            sv = sv[:len(self.feature_names)]

        # ── Rank features ─────────────────────────────────────────────────
        feature_contributions = list(zip(self.feature_names, sv))
        sorted_positive = sorted(
            [(n, v) for n, v in feature_contributions if v > 0],
            key=lambda x: x[1], reverse=True,
        )
        sorted_negative = sorted(
            [(n, v) for n, v in feature_contributions if v < 0],
            key=lambda x: x[1],
        )

        top_positive = [
            {
                "feature": name,
                "value": round(feature_values.get(name, 0.0), 4),
                "shap_contribution": round(val, 6),
                "direction": "positive",
                "interpretation": (
                    f"The model prediction was positively influenced by {name}."
                ),
            }
            for name, val in sorted_positive[:top_n]
        ]
        top_negative = [
            {
                "feature": name,
                "value": round(feature_values.get(name, 0.0), 4),
                "shap_contribution": round(val, 6),
                "direction": "negative",
                "interpretation": (
                    f"The model prediction was negatively influenced by {name}."
                ),
            }
            for name, val in sorted_negative[:top_n]
        ]

        logger.info(
            "SHAP explanation: model=%s task=%s top_pos=%d top_neg=%d",
            self.model_name, self.task, len(top_positive), len(top_negative),
        )

        return SHAPExplanation(
            model_name=self.model_name,
            model_version=self.model_version,
            task=self.task,
            predicted_class=predicted_class,
            model_probability=model_probability,
            base_value=base_value,
            feature_names=self.feature_names,
            feature_values=[feature_values.get(col, 0.0) for col in self.feature_names],
            shap_values=sv,
            top_positive_features=top_positive,
            top_negative_features=top_negative,
        )


