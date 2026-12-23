from collections import Counter

class PopularityRecommender:
    def __init__(self):
        self.topic_counts = Counter()
        
    def fit(self, interaction_logs):
        """
        Counts the historical interaction frequency of topics across all learners.
        """
        for log in interaction_logs:
            self.topic_counts[log['topic_id']] += 1
            
    def recommend(self, valid_topics, top_k=5):
        """
        Baseline 3: Selects topics with the highest historical interaction frequency.
        """
        # Filter counter to only valid topics
        valid_counts = {t: self.topic_counts.get(t, 0) for t in valid_topics}
        
        # Sort by popularity descending
        sorted_topics = sorted(valid_counts.items(), key=lambda x: x[1], reverse=True)
        return [t[0] for t in sorted_topics[:top_k]]
