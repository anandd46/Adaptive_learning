"""
EdNet-KT1 Prediction Interface.

Accepts strictly historical student features (never current user_answer,
correct_answer, or is_correct) and returns:
  - probability_correct
  - predicted_class (0 or 1)
  - model_name
  - model_version
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml_pipeline" / "artifacts" / "ednet_kt1" / "best_ednet_kt1_model.pkl"
FORBIDDEN_INPUT_KEYS = {"user_answer", "correct_answer", "is_correct"}


def predict_next_correctness(
    historical_features: dict[str, float | int],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """
    Predict probability of answering the next question correctly from historical features.
    Rejects any payload containing current answer or correctness labels.
    """
    leaked = FORBIDDEN_INPUT_KEYS.intersection(historical_features.keys())
    if leaked:
        raise ValueError(f"Leakage guard triggered: forbidden keys in input: {sorted(leaked)}")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved EdNet-KT1 model not found at {model_path}. "
            "Provide verified EdNet Contents questions.csv and run preprocess.py -> train.py -> evaluate.py."
        )

    bundle = joblib.load(model_path)
    est = bundle["estimator"]
    fcols: list[str] = bundle["feature_columns"]
    version: str = bundle.get("model_version", "unknown")

    missing = [c for c in fcols if c not in historical_features]
    if missing:
        raise ValueError(f"Missing required historical features: {missing}")

    X = pd.DataFrame([{c: float(historical_features[c]) for c in fcols}])
    prob_correct = float(est.predict_proba(X)[0, 1])
    pred_class = int(est.predict(X)[0])

    return {
        "probability_correct": round(prob_correct, 6),
        "predicted_class": pred_class,
        "model_name": bundle.get("model_name", "unknown"),
        "model_version": version,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single prediction with saved EdNet-KT1 model.")
    parser.add_argument("--features-json", type=str, default=None, help="JSON dict of historical features")
    parser.add_argument("--features-file", type=Path, default=None, help="Path to JSON file of historical features")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if args.features_file is not None:
        feats = json.loads(args.features_file.read_text(encoding="utf-8"))
    elif args.features_json is not None:
        feats = json.loads(args.features_json)
    else:
        parser.error("Provide either --features-json or --features-file")
    print(json.dumps(predict_next_correctness(feats, model_path=args.model_path), indent=2))


if __name__ == "__main__":
    main()
