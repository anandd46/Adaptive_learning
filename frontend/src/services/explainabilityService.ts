import { apiClient } from './apiClient';
import { SuccessResponse, ExplanationResponse } from '@/types/api';

export const explainabilityService = {
  async getGapExplanation(topicId: string) {
    const response = await apiClient.get<SuccessResponse<ExplanationResponse>>(`/explain/students/me/knowledge-gaps/${topicId}`);
    return response.data.data;
  },

  async getRecommendationExplanation(recommendationId: string) {
    const response = await apiClient.get<SuccessResponse<ExplanationResponse>>(`/explain/students/me/recommendations/${recommendationId}`);
    return response.data.data;
  },

  async getLearningPathExplanation(topicId: string) {
    const response = await apiClient.get<SuccessResponse<ExplanationResponse>>(`/explain/students/me/learning-path/${topicId}`);
    return response.data.data;
  },

  async getStudyPlanExplanation(topicId: string) {
    const response = await apiClient.get<SuccessResponse<ExplanationResponse>>(`/explain/students/me/learning-path/${topicId}`);
    return response.data.data;
  },

  async getTeacherRecommendationExplanation(studentId: string, recommendationId: string) {
    const response = await apiClient.get<SuccessResponse<ExplanationResponse>>(`/explain/teacher/students/${studentId}/recommendations/${recommendationId}`);
    return response.data.data;
  }
};
