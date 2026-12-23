"""
Model Persistence — Phase 4 (Machine Learning).

Saves and loads trained models together with their metadata using joblib
(already a project dependency via scikit-learn).

Each saved artifact is a directory containing:
  - model.joblib        — the fitted sklearn estimator / Pipeline
  - metadata.json       — training and dataset provenance

Directory naming convention:
  {model_store_dir}/{task}/{model_name}/v{version}/

Version is a timestamp string: YYYYMMDD_HHMMSS (UTC).

IMPORTANT: Large model binaries should not be committed to the repository.
The model_store_dir (from Settings) should be git-ignored.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from app.config import get_settings

logger = logging.getLogger(__name__)

_MODEL_FILENAME = "model.joblib"
_METADATA_FILENAME = "metadata.json"

# ─── Model Registry File ─────────────────────────────────────────────────────
# A flat JSON list of all saved models for the model-status API endpoint.
_REGISTRY_FILENAME = "model_registry.json"


def _get_model_store() -> Path:
    """Return the model store directory from Settings, creating it if needed."""
    settings = get_settings()
    store = Path(settings.model_store_dir).resolve()
    store.mkdir(parents=True, exist_ok=True)
    return store


def save_model(
    trained_model: Any,  # TrainedModel — avoid circular import
    eval_metrics: dict[str, Any] | None = None,
    version: str | None = None,
) -> str:
    """
    Persist a TrainedModel artifact to disk.

    Directory structure:
      {model_store_dir}/{task}/{model_name}/v{version}/model.joblib
      {model_store_dir}/{task}/{model_name}/v{version}/metadata.json

    Args:
        trained_model:  TrainedModel instance to save.
        eval_metrics:   Optional evaluation metrics dict to embed in metadata.
        version:        Version string (defaults to UTC timestamp).

    Returns:
        Absolute path string to the saved model directory.
    """
    if version is None:
        version = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")

    store = _get_model_store()
    model_dir = store / trained_model.task / trained_model.model_name / f"v{version}"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save estimator
    model_path = model_dir / _MODEL_FILENAME
    joblib.dump(trained_model.estimator, model_path)

    # Build complete metadata
    metadata = {
        **trained_model.train_metadata,
        "model_version": version,
        "eval_metrics": eval_metrics or {},
        "model_path": str(model_path),
        "saved_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    metadata_path = model_dir / _METADATA_FILENAME
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    # Update registry
    _update_registry(store, trained_model, version, str(model_dir), metadata)

    logger.info(
        "Model saved: %s/%s v%s → %s",
        trained_model.task,
        trained_model.model_name,
        version,
        model_dir,
    )
    return str(model_dir)


def load_model(
    task: str,
    model_name: str,
    version: str = "latest",
) -> tuple[Any, dict[str, Any]]:
    """
    Load a trained model and its metadata from disk.

    Args:
        task:        Task identifier (e.g. "mastery_classification").
        model_name:  Model identifier (e.g. "random_forest").
        version:     Version string or "latest" (default).

    Returns:
        (estimator, metadata_dict)

    Raises:
        FileNotFoundError: If model artifact does not exist.
    """
    store = _get_model_store()
    task_dir = store / task / model_name

    if not task_dir.exists():
        raise FileNotFoundError(
            f"No saved models found for task={task!r} model={model_name!r} "
            f"at {task_dir}"
        )

    if version == "latest":
        # Find the most recent non-deprecated version directory
        all_version_dirs = sorted(
            [d for d in task_dir.iterdir() if d.is_dir() and d.name.startswith("v")],
            key=lambda d: d.name,
        )
        if not all_version_dirs:
            raise FileNotFoundError(
                f"No version directories found under {task_dir}"
            )

        # Filter out deprecated versions when selecting "latest"
        non_deprecated = []
        for d in all_version_dirs:
            meta_p = d / _METADATA_FILENAME
            if meta_p.exists():
                try:
                    with open(meta_p, encoding="utf-8") as mf:
                        m = json.load(mf)
                    if m.get("deprecated", False):
                        logger.warning(
                            "Skipping deprecated model version: %s (reason: %s)",
                            d.name,
                            m.get("deprecation_reason", "unknown"),
                        )
                        continue
                except (json.JSONDecodeError, OSError):
                    pass
            non_deprecated.append(d)

        if non_deprecated:
            model_dir = non_deprecated[-1]
        else:
            # All versions are deprecated — load the newest anyway but warn loudly
            model_dir = all_version_dirs[-1]
            logger.error(
                "ALL versions of %s/%s are deprecated (target leakage). "
                "Loading newest deprecated version for compatibility. "
                "Retrain the model on clean data to remove this warning.",
                task, model_name,
            )
    else:
        model_dir = task_dir / f"v{version}"
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

    model_path = model_dir / _MODEL_FILENAME
    metadata_path = model_dir / _METADATA_FILENAME

    if not model_path.exists():
        raise FileNotFoundError(f"model.joblib not found at {model_path}")

    estimator = joblib.load(model_path)

    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)

    logger.info(
        "Model loaded: %s/%s %s",
        task,
        model_name,
        model_dir.name,
    )
    return estimator, metadata


def list_saved_models(task: str | None = None) -> list[dict[str, Any]]:
    """
    List all saved model artifacts, optionally filtered by task.

    Returns:
        List of metadata dicts (one per saved version).
    """
    store = _get_model_store()
    registry_path = store / _REGISTRY_FILENAME

    if not registry_path.exists():
        return []

    with open(registry_path, encoding="utf-8") as f:
        registry: list[dict[str, Any]] = json.load(f)

    if task is not None:
        registry = [r for r in registry if r.get("task") == task]

    return registry


def model_exists(task: str, model_name: str) -> bool:
    """Return True if at least one version of the model is saved."""
    store = _get_model_store()
    task_dir = store / task / model_name
    if not task_dir.exists():
        return False
    return any(d.is_dir() and d.name.startswith("v") for d in task_dir.iterdir())


def _update_registry(
    store: Path,
    trained_model: Any,
    version: str,
    model_dir: str,
    metadata: dict[str, Any],
) -> None:
    """Append an entry to the model registry JSON file."""
    registry_path = store / _REGISTRY_FILENAME

    registry: list[dict[str, Any]] = []
    if registry_path.exists():
        try:
            with open(registry_path, encoding="utf-8") as f:
                registry = json.load(f)
        except (json.JSONDecodeError, OSError):
            registry = []

    entry = {
        "task": trained_model.task,
        "model_name": trained_model.model_name,
        "model_version": version,
        "model_dir": model_dir,
        "n_features": len(trained_model.feature_columns),
        "saved_at": metadata.get("saved_at", ""),
        "eval_metrics_summary": {
            k: metadata.get("eval_metrics", {}).get(k)
            for k in ["accuracy", "f1_score", "roc_auc"]
        },
    }
    registry.append(entry)

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, default=str)
