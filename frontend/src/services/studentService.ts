/**
 * Student API service — all endpoints + response shapes verified 2026-10-17.
 */
import { apiClient } from './apiClient';
import {
  StudentTopicMastery,
  KnowledgeGap,
  LearningRecommendation,
  LearningPathResponse,
  StudyPlanDbResponse,
  PaginatedResponse,
  SuccessResponse,
} from '@/types/api';

export const studentService = {
  // ── Phase 2 — Mastery ──────────────────────────────────────────────────────
  // GET /students/me/mastery → PaginatedResponse<StudentTopicMastery>
  async getMastery(): Promise<StudentTopicMastery[]> {
    const response = await apiClient.get<PaginatedResponse<StudentTopicMastery>>(
      '/students/me/mastery'
    );
    return response.data.data;
  },

  // ── Phase 3 — Knowledge Gaps ───────────────────────────────────────────────
  // GET /students/me/knowledge-gaps → SuccessResponse<KnowledgeGap[]>
  async getKnowledgeGaps(): Promise<KnowledgeGap[]> {
    const response = await apiClient.get<SuccessResponse<KnowledgeGap[]>>(
      '/students/me/knowledge-gaps'
    );
    return response.data.data;
  },

  // ── Phase 5 — Recommendations ──────────────────────────────────────────────
  // GET /students/me/recommendations → RecommendationListResponse
  async getRecommendations(): Promise<LearningRecommendation[]> {
    const response = await apiClient.get<SuccessResponse<LearningRecommendation[]>>(
      '/students/me/recommendations'
    );
    // Backend returns { success, data: [...], total, page, page_size }
    return response.data.data;
  },

  async generateRecommendations(): Promise<LearningRecommendation[]> {
    const response = await apiClient.post<SuccessResponse<LearningRecommendation[]>>(
      '/students/me/recommendations/generate',
      {}
    );
    return response.data.data;
  },

  // ── Phase 5 — Learning Path ────────────────────────────────────────────────
  // GET /students/me/learning-path → LearningPathResponse (NOT a flat array)
  // Shape: { success, student_id, items: [...], total_items, generated_at }
  async getLearningPath(): Promise<LearningPathResponse> {
    const response = await apiClient.get<LearningPathResponse>('/students/me/learning-path');
    return response.data;
  },

  async generateLearningPath(): Promise<LearningPathResponse> {
    const response = await apiClient.post<LearningPathResponse>(
      '/students/me/learning-path/generate',
      {}
    );
    return response.data;
  },

  // ── Phase 5 — Study Plan ───────────────────────────────────────────────────
  // GET /students/me/study-plan → StudyPlanDbResponse (404 if none exists)
  // Shape: { id, student_id, plan_date, plan_type, total_minutes, status, items: [...] }
  async getStudyPlan(): Promise<StudyPlanDbResponse | null> {
    try {
      const response = await apiClient.get<StudyPlanDbResponse>('/students/me/study-plan');
      return response.data;
    } catch (err: any) {
      // 404 = no plan exists yet
      if (err?.response?.status === 404) return null;
      throw err;
    }
  },

  async generateStudyPlan(): Promise<StudyPlanDbResponse> {
    const response = await apiClient.post<StudyPlanDbResponse>(
      '/students/me/study-plan/generate',
      {}
    );
    return response.data;
  },

  async updateStudyPlanItem(itemId: string, completed: boolean): Promise<void> {
    await apiClient.patch(`/students/me/study-plan/items/${itemId}`, { completed });
  },

  // ── Phase 2 — Profile ──────────────────────────────────────────────────────
  async getProfile() {
    const response = await apiClient.get<SuccessResponse<any>>('/students/me/profile');
    return response.data.data;
  },

  async getPerformance() {
    const response = await apiClient.get<SuccessResponse<any>>('/students/me/performance');
    return response.data.data;
  },
};
