import argparse
import sys

from research.experiments.prediction_eval import run_prediction_experiment
from research.experiments.recommendation_eval import run_recommendation_experiment
from research.experiments.graph_eval import run_graph_experiment
from research.experiments.explainability_eval import run_explainability_experiment
from research.experiments.rag_eval import run_rag_experiment

def main():
    parser = argparse.ArgumentParser(description="Adaptive Learning Research Evaluation Runner")
    parser.add_argument(
        "--experiment", 
        type=str, 
        required=True,
        choices=["prediction", "recommendation", "knowledge_graph", "explainability", "rag", "full_system"],
        help="The experiment to run"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    print(f"==================================================")
    print(f"Research Evaluation Framework")
    print(f"Experiment: {args.experiment}")
    print(f"Seed: {args.seed}")
    print(f"==================================================")
    
    if args.experiment == "prediction":
        run_prediction_experiment(seed=args.seed)
    elif args.experiment == "recommendation":
        run_recommendation_experiment(seed=args.seed)
    elif args.experiment == "knowledge_graph":
        run_graph_experiment(seed=args.seed)
    elif args.experiment == "explainability":
        run_explainability_experiment(seed=args.seed)
    elif args.experiment == "rag":
        run_rag_experiment(seed=args.seed)
    elif args.experiment == "full_system":
        print("Running full system evaluation pipeline...")
        run_prediction_experiment(seed=args.seed)
        run_recommendation_experiment(seed=args.seed)
        run_graph_experiment(seed=args.seed)
        run_explainability_experiment(seed=args.seed)
        run_rag_experiment(seed=args.seed)
        print("Full system evaluation completed.")
    else:
        print(f"Unknown experiment: {args.experiment}")
        sys.exit(1)

if __name__ == "__main__":
    main()
