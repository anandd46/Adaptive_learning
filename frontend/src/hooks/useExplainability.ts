import { useQuery } from '@tanstack/react-query';
import { explainabilityService } from '@/services/explainabilityService';

export function useGapExplanation(topicId: string) {
  return useQuery({
    queryKey: ['explain-gap', topicId],
    queryFn: () => explainabilityService.getGapExplanation(topicId),
    enabled: !!topicId,
  });
}

export function useRecommendationExplanation(recommendationId: string) {
  return useQuery({
    queryKey: ['explain-recommendation', recommendationId],
    queryFn: () => explainabilityService.getRecommendationExplanation(recommendationId),
    enabled: !!recommendationId,
  });
}

export function useLearningPathExplanation(topicId: string) {
  return useQuery({
    queryKey: ['explain-learning-path', topicId],
    queryFn: () => explainabilityService.getLearningPathExplanation(topicId),
    enabled: !!topicId,
  });
}

export function useTeacherRecommendationExplanation(studentId: string, recommendationId: string) {
  return useQuery({
    queryKey: ['explain-teacher-rec', studentId, recommendationId],
    queryFn: () => explainabilityService.getTeacherRecommendationExplanation(studentId, recommendationId),
    enabled: !!studentId && !!recommendationId,
  });
}
