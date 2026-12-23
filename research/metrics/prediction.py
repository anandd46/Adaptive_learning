import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def evaluate_prediction(y_true, y_pred, y_prob=None):
    """
    Computes classification metrics for learner outcome prediction.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0, average='weighted'),
        "recall": recall_score(y_true, y_pred, zero_division=0, average='weighted'),
        "f1": f1_score(y_true, y_pred, zero_division=0, average='weighted')
    }
    
    if y_prob is not None:
        try:
            # Handle multi-class or binary
            if len(np.unique(y_true)) == 2:
                metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1] if y_prob.ndim > 1 else y_prob)
            else:
                metrics["roc_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovo")
        except ValueError:
            # e.g., only one class present in y_true
            metrics["roc_auc"] = None
            
    return metrics
