/**
 * Student React Query hooks — aligned with actual service response shapes.
 */
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { studentService } from '@/services/studentService';

export function useMastery() {
  return useQuery({
    queryKey: ['student-mastery'],
    queryFn: () => studentService.getMastery(),
  });
}

export function useKnowledgeGaps() {
  return useQuery({
    queryKey: ['student-gaps'],
    queryFn: () => studentService.getKnowledgeGaps(),
  });
}

export function useRecommendations() {
  return useQuery({
    queryKey: ['student-recommendations'],
    queryFn: () => studentService.getRecommendations(),
  });
}

/** Returns the full LearningPathResponse object (with .items[]) */
export function useLearningPath() {
  return useQuery({
    queryKey: ['student-learning-path'],
    queryFn: () => studentService.getLearningPath(),
  });
}

/** Returns StudyPlanDbResponse | null (null when no plan exists yet) */
export function useStudyPlan() {
  return useQuery({
    queryKey: ['student-study-plan'],
    queryFn: () => studentService.getStudyPlan(),
  });
}

/** Mutation: generate a new study plan */
export function useGenerateStudyPlan() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => studentService.generateStudyPlan(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['student-study-plan'] });
    },
  });
}

/** Mutation: generate a new learning path */
export function useGenerateLearningPath() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => studentService.generateLearningPath(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['student-learning-path'] });
    },
  });
}

/** Mutation: update a study plan item completion */
export function useUpdateStudyPlanItem() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ itemId, completed }: { itemId: string; completed: boolean }) =>
      studentService.updateStudyPlanItem(itemId, completed),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['student-study-plan'] });
    },
  });
}
