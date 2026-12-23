import numpy as np

def precision_at_k(recommended, relevant, k=5):
    """
    Computes Precision@K.
    """
    if not recommended:
        return 0.0
    rec_k = recommended[:k]
    hits = sum(1 for r in rec_k if r in relevant)
    return hits / len(rec_k)

def recall_at_k(recommended, relevant, k=5):
    """
    Computes Recall@K.
    """
    if not relevant:
        return 1.0  # Or undefined, depending on convention; returning 1.0 if no relevant items
    rec_k = recommended[:k]
    hits = sum(1 for r in rec_k if r in relevant)
    return hits / len(relevant)

def hit_rate_at_k(recommended, relevant, k=5):
    """
    Computes Hit Rate@K (1 if at least one relevant item is in top K, else 0).
    """
    rec_k = recommended[:k]
    for r in rec_k:
        if r in relevant:
            return 1.0
    return 0.0

def evaluate_recommendations(recommended_lists, relevant_lists, k=5):
    """
    Evaluate recommendation metrics across a batch of queries/users.
    """
    precisions = [precision_at_k(rec, rel, k) for rec, rel in zip(recommended_lists, relevant_lists)]
    recalls = [recall_at_k(rec, rel, k) for rec, rel in zip(recommended_lists, relevant_lists)]
    hit_rates = [hit_rate_at_k(rec, rel, k) for rec, rel in zip(recommended_lists, relevant_lists)]
    
    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"hit_rate@{k}": float(np.mean(hit_rates))
    }
