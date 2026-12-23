"""
Model definitions — Phase 4 (Machine Learning).

Three classifiers are implemented:
  1. Logistic Regression  (interpretable baseline)
  2. Random Forest        (ensemble)
  3. XGBoost              (gradient boosting)

All return sklearn-compatible estimators wrapped in a common interface.

Each model is configured with a fixed random_state equal to RANDOM_SEED for
reproducibility.  Hyperparameters are intentionally kept at sensible defaults
appropriate for small datasets (as expected with synthetic data).

⚠️  With synthetic data, these models may produce metrics that are
meaningless or misleadingly high.  Always label synthetic results:
"SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS".
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

from app.ml.dataset import RANDOM_SEED

# ─── Model Identifiers ───────────────────────────────────────────────────────
MODEL_LOGISTIC_REGRESSION = "logistic_regression"
MODEL_RANDOM_FOREST = "random_forest"
MODEL_XGBOOST = "xgboost"

ALL_MODELS = [MODEL_LOGISTIC_REGRESSION, MODEL_RANDOM_FOREST, MODEL_XGBOOST]


def build_logistic_regression(
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """
    Logistic Regression wrapped in a sklearn Pipeline with StandardScaler.

    Used as the INTERPRETABLE BASELINE.  Logistic Regression is sensitive
    to feature scale, so scaling is mandatory.

    Args:
        C:            Inverse regularization strength (higher = less regularization).
        max_iter:     Maximum iterations for the solver.
        random_state: Fixed random seed for reproducibility.

    Returns:
        sklearn Pipeline: [StandardScaler → LogisticRegression]
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
            class_weight="balanced",
        )),
    ])


def build_random_forest(
    n_estimators: int = 100,
    max_depth: int | None = None,
    random_state: int = RANDOM_SEED,
) -> RandomForestClassifier:
    """
    Random Forest classifier.  No scaling required (tree-based).

    Args:
        n_estimators: Number of trees in the forest.
        max_depth:    Maximum depth per tree (None = unlimited).
        random_state: Fixed random seed.

    Returns:
        RandomForestClassifier
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )


def build_xgboost(
    n_estimators: int = 100,
    max_depth: int = 4,
    learning_rate: float = 0.1,
    random_state: int = RANDOM_SEED,
) -> "XGBClassifier":
    """
    XGBoost classifier.  Requires xgboost package.

    Args:
        n_estimators:  Boosting rounds.
        max_depth:     Maximum tree depth.
        learning_rate: Step size shrinkage (eta).
        random_state:  Fixed seed.

    Raises:
        ImportError: If xgboost is not installed.

    Returns:
        XGBClassifier
    """
    if not _XGB_AVAILABLE:
        raise ImportError(
            "xgboost is not installed. Install with: pip install xgboost"
        )
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        eval_metric="mlogloss",
        use_label_encoder=False,
        verbosity=0,
    )


def get_model(
    name: str,
    **kwargs: object,
) -> Pipeline | RandomForestClassifier | "XGBClassifier":
    """
    Factory function: return a fresh model instance by name.

    Args:
        name:   One of MODEL_LOGISTIC_REGRESSION, MODEL_RANDOM_FOREST,
                MODEL_XGBOOST.
        kwargs: Optional hyperparameter overrides.

    Raises:
        ValueError: Unknown model name.

    Returns:
        Untrained sklearn-compatible estimator.
    """
    if name == MODEL_LOGISTIC_REGRESSION:
        return build_logistic_regression(**kwargs)  # type: ignore[arg-type]
    elif name == MODEL_RANDOM_FOREST:
        return build_random_forest(**kwargs)  # type: ignore[arg-type]
    elif name == MODEL_XGBOOST:
        return build_xgboost(**kwargs)  # type: ignore[arg-type]
    else:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {ALL_MODELS}"
        )
