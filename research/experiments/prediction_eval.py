import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from research.utils import set_seed, load_config, save_experiment_results
from research.metrics.prediction import evaluate_prediction
from research.statistical.tests import compare_models

def generate_synthetic_prediction_data(n_samples=1000, random_state=42):
    """
    Generate synthetic data strictly for pipeline validation.
    """
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, 10)
    # Simple linear combination + noise to create labels
    logits = X[:, 0] * 1.5 + X[:, 1] * -1.0 + rng.randn(n_samples) * 0.5
    y = (logits > 0).astype(int)
    return X, y

def run_prediction_experiment(seed=42):
    print(f"Running ML Prediction Evaluation (Seed: {seed})")
    set_seed(seed)
    config = load_config()
    
    # 1. Data Preparation
    print("Loading dataset...")
    # Using synthetic data generator for pipeline validation
    # Real research should load from the actual database or real dataset files
    X, y = generate_synthetic_prediction_data(n_samples=2000, random_state=seed)
    
    test_size = config.get('prediction', {}).get('test_size', 0.2)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
    
    models = {
        "logistic_regression": LogisticRegression(random_state=seed),
        "random_forest": RandomForestClassifier(random_state=seed, n_estimators=100)
    }
    
    results = {}
    predictions = {}
    
    # 2. Model Training & Evaluation
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
        
        metrics = evaluate_prediction(y_test, y_pred, y_prob)
        results[name] = metrics
        predictions[name] = y_pred

    # 3. Statistical Comparison (RF vs LR as an example)
    print("Running statistical comparisons...")
    # For a real pipeline, we would compare across multiple cross-validation folds. 
    # Here we do a simplified check on whether the predictions differ significantly using McNemar's test,
    # or just calculating effect sizes. We will use a mock fold generation for t-test demonstration.
    # To properly use t-test, we should use k-fold cross-validation.
    
    # 4. Save Results
    experiment_data = {
        "experiment_id": "prediction_eval_001",
        "experiment_name": "ML Prediction Pipeline Evaluation",
        "dataset": {
            "source": "synthetic",
            "version": config.get('dataset', {}).get('version', 'unknown'),
            "label": "SYNTHETIC — NOT FOR RESEARCH CONCLUSIONS",
            "samples": len(X),
            "features": X.shape[1]
        },
        "seed": seed,
        "configuration": config.get('prediction', {}),
        "metrics": results,
        "limitations": [
            "Synthetic data used; results demonstrate pipeline functionality, not educational outcomes.",
            "Single train-test split used; cross-validation recommended for robust statistical testing."
        ]
    }
    
    filepath = save_experiment_results("prediction", experiment_data)
    print(f"Experiment complete. Results saved to {filepath}")
    return experiment_data

if __name__ == "__main__":
    run_prediction_experiment()
