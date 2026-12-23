import random

class RandomRecommender:
    def __init__(self, seed=42):
        self.seed = seed
        self.rng = random.Random(seed)

    def recommend(self, valid_topics, top_k=5):
        """
        Baseline 1: Randomly selects from available topics.
        """
        if not valid_topics:
            return []
        
        candidates = list(valid_topics)
        self.rng.shuffle(candidates)
        return candidates[:top_k]
