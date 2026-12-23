import pytest
from research.metrics.prediction import evaluate_prediction
from research.metrics.recommendation import precision_at_k, recall_at_k, hit_rate_at_k
from research.metrics.graph import count_cycles

def test_prediction_metrics():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 0, 0]
    metrics = evaluate_prediction(y_true, y_pred)
    
    assert metrics['accuracy'] == 0.75
    # precision = 1.0 for class 1 (1 TP, 0 FP), 0.66 for class 0 (2 TN, 1 FN)
    # weighted avg = 0.5 * 1.0 + 0.5 * 0.666 = 0.833
    assert abs(metrics['precision'] - 0.833) < 0.01

def test_recommendation_metrics():
    relevant = ["A", "C"]
    predicted = ["A", "B", "C"]
    
    p_at_3 = precision_at_k(predicted, relevant, k=3)
    r_at_3 = recall_at_k(predicted, relevant, k=3)
    hr_at_3 = hit_rate_at_k(predicted, relevant, k=3)
    
    assert p_at_3 == 2 / 3
    assert r_at_3 == 2 / 2
    assert hr_at_3 == 1.0

def test_graph_cycles():
    edges_with_cycle = [
        {"source_id": "A", "target_id": "B"},
        {"source_id": "B", "target_id": "C"},
        {"source_id": "C", "target_id": "A"},
    ]
    assert count_cycles(edges_with_cycle) > 0
    
    edges_no_cycle = [
        {"source_id": "A", "target_id": "B"},
        {"source_id": "B", "target_id": "C"},
    ]
    assert count_cycles(edges_no_cycle) == 0
