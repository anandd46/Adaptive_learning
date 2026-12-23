import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from research.utils import set_seed, load_config, save_experiment_results
from research.metrics.graph import evaluate_graph_structure, evaluate_sequence_validity

def get_actual_graph_data():
    """
    In a real scenario, this fetches from the Knowledge Graph Service or DB.
    Here we build a deterministic valid DAG for testing the pipeline.
    """
    nodes = [{"id": f"t{i}", "name": f"Topic {i}"} for i in range(1, 6)]
    edges = [
        {"id": "e1", "source_id": "t1", "target_id": "t2", "relationship_type": "PREREQUISITE_OF"},
        {"id": "e2", "source_id": "t2", "target_id": "t3", "relationship_type": "PREREQUISITE_OF"},
        {"id": "e3", "source_id": "t1", "target_id": "t4", "relationship_type": "PREREQUISITE_OF"},
    ]
    return {"nodes": nodes, "edges": edges}

def run_graph_experiment(seed=42):
    print(f"Running Knowledge Graph Evaluation (Seed: {seed})")
    set_seed(seed)
    config = load_config()
    
    graph_data = get_actual_graph_data()
    
    # 1. Structural Evaluation
    structural_metrics = evaluate_graph_structure(graph_data)
    
    # 2. Sequence Validity
    valid_sequence = ["t1", "t2", "t3", "t4", "t5"]
    invalid_sequence = ["t3", "t2", "t1", "t5", "t4"] # Violates t1->t2->t3
    
    valid_metrics = evaluate_sequence_validity(valid_sequence, graph_data['edges'])
    invalid_metrics = evaluate_sequence_validity(invalid_sequence, graph_data['edges'])
    
    # 3. Save Results
    experiment_data = {
        "experiment_id": "graph_eval_001",
        "experiment_name": "Knowledge Graph Structural Evaluation",
        "dataset": {
            "source": "synthetic",
            "version": config.get('dataset', {}).get('version', 'unknown'),
            "label": "SYNTHETIC — NOT FOR RESEARCH CONCLUSIONS",
        },
        "seed": seed,
        "configuration": config.get('knowledge_graph', {}),
        "metrics": {
            "structure": structural_metrics,
            "sequence_valid_example": valid_metrics,
            "sequence_invalid_example": invalid_metrics
        },
        "limitations": [
            "Graph educational correctness is not evaluated, only mathematical structure."
        ]
    }
    
    filepath = save_experiment_results("knowledge_graph", experiment_data)
    print(f"Experiment complete. Results saved to {filepath}")
    return experiment_data

if __name__ == "__main__":
    run_graph_experiment()
