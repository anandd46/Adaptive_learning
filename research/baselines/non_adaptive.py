class StaticCurriculumRecommender:
    def __init__(self, curriculum_sequence):
        """
        Baseline 2: Static sequence strategy.
        curriculum_sequence: A strict ordered list of topic IDs.
        """
        self.curriculum_sequence = curriculum_sequence

    def recommend(self, completed_topics, top_k=5):
        """
        Recommends the next topics in the fixed sequence that haven't been completed.
        """
        completed_set = set(completed_topics)
        recommendations = []
        
        for topic in self.curriculum_sequence:
            if topic not in completed_set:
                recommendations.append(topic)
                if len(recommendations) >= top_k:
                    break
                    
        return recommendations
