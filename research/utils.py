import os
import json
import random
from datetime import datetime, timezone
import numpy as np

def set_seed(seed: int = 42):
    """Set deterministic seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    # Also set scikit-learn global behavior if needed
    os.environ['PYTHONHASHSEED'] = str(seed)

def load_config(path: str = "research/config/experiment_config.json") -> dict:
    with open(path, 'r') as f:
        return json.load(f)

def save_experiment_results(experiment_id: str, data: dict):
    """Saves structured experiment results."""
    base_dir = os.path.join("research", "results", experiment_id)
    os.makedirs(base_dir, exist_ok=True)
    
    timestamp = datetime.now(timezone.utc).isoformat()
    data['timestamp'] = timestamp
    
    filepath = os.path.join(base_dir, f"results_{int(datetime.now().timestamp())}.json")
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
        
    return filepath
