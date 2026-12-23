import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from research.utils import set_seed, load_config, save_experiment_results
from research.metrics.recommendation import evaluate_recommendations
from research.baselines.random_recommender import RandomRecommender
from research.baselines.popularity_recommender import PopularityRecommender

def run_recommendation_experiment(seed=42):
    print(f"Running Adaptive Recommendation Evaluation (Seed: {seed})")
    set_seed(seed)
    config = load_config()
    top_k = config.get('recommendation', {}).get('top_k', 5)
    
    # 1. Data Mocking
    # In a real environment, this queries the Adaptive Engine and historical interactions
    valid_topics = [f"topic_{i}" for i in range(1, 21)]
    
    # Synthesize test cases
    test_cases = []
    for i in range(100):
        # Fake ground truth relevant topics (e.g. active gaps)
        relevant = [valid_topics[i % 5], valid_topics[(i+2) % 20]] 
        test_cases.append(relevant)
        
    # 2. Baselines
    random_rec = RandomRecommender(seed=seed)
    pop_rec = PopularityRecommender()
    
    # Fake historical data for popularity
    fake_logs = [{'topic_id': valid_topics[i % 8]} for i in range(500)]
    pop_rec.fit(fake_logs)
    
    results = {}
    
    # Random Baseline
    random_preds = [random_rec.recommend(valid_topics, top_k) for _ in test_cases]
    results['random_baseline'] = evaluate_recommendations(random_preds, test_cases, k=top_k)
    
    # Popularity Baseline
    pop_preds = [pop_rec.recommend(valid_topics, top_k) for _ in test_cases]
    results['popularity_baseline'] = evaluate_recommendations(pop_preds, test_cases, k=top_k)
    
    # 3. Save Results
    experiment_data = {
        "experiment_id": "recommendation_eval_001",
        "experiment_name": "Adaptive Recommendation Evaluation",
        "dataset": {
            "source": "synthetic",
            "version": config.get('dataset', {}).get('version', 'unknown'),
            "label": "SYNTHETIC — NOT FOR RESEARCH CONCLUSIONS",
            "test_cases": len(test_cases)
        },
        "seed": seed,
        "configuration": config.get('recommendation', {}),
        "metrics": results,
        "limitations": [
            "Synthetic ground truth used.",
            "Does not replace real-world A/B testing."
        ]
    }
    
    filepath = save_experiment_results("recommendation", experiment_data)
    print(f"Experiment complete. Results saved to {filepath}")
    return experiment_data

if __name__ == "__main__":
    run_recommendation_experiment()
