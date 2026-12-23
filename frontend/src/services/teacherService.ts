/**
 * Teacher API service — endpoints verified against backend 2026-10-17.
 * Backend prefix: /teacher (singular, NOT /teachers)
 * Backend StudentMasterySummary fields: student_id, full_name, email,
 *   overall_mastery, engagement_score, topics_started, topics_mastered,
 *   current_streak_days, at_risk (bool)
 */
import { apiClient } from './apiClient';
import { SuccessResponse, StudentTopicMastery, KnowledgeGap } from '@/types/api';

export interface TeacherDashboardData {
  total_students: number;
  active_students_7d: number;
  at_risk_count: number;
  average_class_mastery: number;
  topics_with_most_gaps: Array<{ topic_id: string; topic_title: string; gap_count: number }>;
  class_accuracy_by_topic: Array<{
    topic_id: string;
    title?: string;
    topic_title?: string;
    avg_accuracy: number;
  }>;
}

// Matches backend StudentMasterySummary schema exactly
export interface StudentListItem {
  student_id: string;
  full_name: string;
  email: string;
  overall_mastery: number;
  engagement_score: number;
  topics_started: number;
  topics_mastered: number;
  current_streak_days: number;
  at_risk: boolean;  // bool, NOT at_risk_status string
}

export const teacherService = {
  // GET /teacher/dashboard → SuccessResponse<TeacherDashboardData>
  async getDashboard(): Promise<TeacherDashboardData> {
    const response = await apiClient.get<SuccessResponse<TeacherDashboardData>>('/teacher/dashboard');
    return response.data.data;
  },

  // GET /teacher/students → PaginatedResponse<StudentListItem>
  async getStudents(page = 1, pageSize = 50): Promise<StudentListItem[]> {
    const response = await apiClient.get<any>(
      `/teacher/students?page=${page}&page_size=${pageSize}`
    );
    const data = response.data;
    if (Array.isArray(data.data)) return data.data;
    if (Array.isArray(data)) return data;
    return data.data ?? [];
  },

  // GET /teacher/students/{id} → SuccessResponse<LearnerProfile>
  async getStudentProfile(studentId: string) {
    const response = await apiClient.get<SuccessResponse<any>>(
      `/teacher/students/${studentId}`
    );
    return response.data.data;
  },

  // GET /teacher/students/{id}/mastery
  async getStudentMastery(studentId: string): Promise<StudentTopicMastery[]> {
    const response = await apiClient.get<any>(
      `/teacher/students/${studentId}/mastery`
    );
    const data = response.data;
    if (Array.isArray(data.data)) return data.data;
    return [];
  },

  // GET /teacher/students/{id}/knowledge-gaps
  async getStudentGaps(studentId: string): Promise<KnowledgeGap[]> {
    const response = await apiClient.get<SuccessResponse<KnowledgeGap[]>>(
      `/teacher/students/${studentId}/knowledge-gaps`
    );
    return response.data.data;
  },
};
