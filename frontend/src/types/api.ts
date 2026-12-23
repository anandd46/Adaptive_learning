/**
 * Frontend API TypeScript types — aligned with actual backend responses.
 * Backend field mappings verified against FastAPI schemas 2026-10-17.
 */

// ─── Auth ─────────────────────────────────────────────────────────────────────
export interface User {
  id: string;
  email: string;
  role: 'student' | 'teacher' | 'admin';
}

// ─── Topic ────────────────────────────────────────────────────────────────────
export interface Topic {
  id: string;
  title: string;
  description?: string;
  subject_area?: string;
  difficulty_level?: string;
}

// ─── Phase 2 — Mastery ───────────────────────────────────────────────────────
// Backend TopicMasteryResponse: topic_title (NOT topic_name)
export interface StudentTopicMastery {
  topic_id: string;
  topic_title: string;       // backend field: topic_title
  topic_name?: string;       // alias for backward compat
  mastery_score: number;     // 0..1 float
  mastery_level: string;
  confidence: number;
  attempts: number;
  correct_count: number;
  recent_accuracy: number;
  average_accuracy: number;
  last_assessed_at?: string;
}

// ─── Phase 3 — Knowledge Gaps ────────────────────────────────────────────────
// Backend KnowledgeGapResponse
export interface KnowledgeGap {
  id: string;
  topic_id: string;
  topic_title: string | null;
  topic_name?: string;       // alias
  gap_score: number;         // 0..1
  severity: string;          // 'low' | 'medium' | 'high' | 'critical'
  priority: number;
  confidence: number;
  evidence: Record<string, any>;
  affected_concepts: any[];
  prerequisite_info: Record<string, any>;
  is_active: boolean;
  detected_at: string;
  resolved_at?: string | null;
}

// ─── Phase 5 — Recommendations ───────────────────────────────────────────────
// Backend RecommendationResponse — uses alias: score → recommendation_score
export interface LearningRecommendation {
  id: string;
  student_id: string;
  topic_id: string | null;
  topic_title?: string;
  recommendation_type: string;
  recommendation_score: number; // backend alias: score → recommendation_score
  score?: number;               // raw field name from backend
  confidence: number;
  priority: number;
  status: string;
  context_snapshot: {
    rationale?: string;
    mastery?: number;
    topic_title?: string;
    [key: string]: any;
  };
  created_at: string;
  acted_on_at?: string | null;
}

// ─── Phase 5 — Learning Path ─────────────────────────────────────────────────
// Backend LearningPathItemResponse
export interface LearningPathItem {
  order_index: number;
  topic_id: string;
  topic_title: string;         // backend field: topic_title
  action_type: string;
  difficulty: string;
  priority: number;
  recommendation_score: number;
  reason: string;
  mastery_score: number;
  recommendation_id?: string | null;
}

// Backend LearningPathResponse — NOT a flat array!
// Shape: { success, student_id, items: [...], total_items, generated_at }
export interface LearningPathResponse {
  success: boolean;
  student_id: string;
  items: LearningPathItem[];
  total_items: number;
  generated_at: string;
  disclaimer?: string;
}

// ─── Phase 5 — Study Plan ────────────────────────────────────────────────────
// Backend StudyPlanItemResponse
export interface StudyPlanItemResponse {
  id: string;
  order_index: number;
  topic_id: string | null;
  topic_title?: string;        // enriched by some endpoints
  activity_type: string;
  duration_minutes: number;
  reason: string | null;
  completed: boolean;
  completed_at?: string | null;
}

// Backend StudyPlanDbResponse (GET /students/me/study-plan) — nested object!
export interface StudyPlanDbResponse {
  id: string;
  student_id: string;
  plan_date: string;
  plan_type: string;
  total_minutes: number;
  status: string;
  created_at: string;
  items: StudyPlanItemResponse[];
}

// Legacy alias kept for backward compat
export type StudyPlanItem = StudyPlanItemResponse;

// ─── Phase 8 — Explainability ────────────────────────────────────────────────
export interface FeatureContribution {
  feature_name: string;
  contribution_value: number;
  feature_value?: number;
  description: string;
}

export interface ExplanationResponse {
  explanation_id: string;
  target_id: string;
  target_type: string;
  explanation_type: string;
  method_used: string;
  confidence: number;
  summary: string;
  features: FeatureContribution[];
  rules: string[];
  evidence_used: string[];
  created_at: string;
}

// ─── Phase 9 — Knowledge Graph ───────────────────────────────────────────────
// Backend GraphVisualizationResponse: nodes have 'label', edges have 'source_node_id'/'target_node_id'
export interface GraphNode {
  id: string;
  label: string;              // backend field: label (NOT name)
  name?: string;              // alias for backward compat
  description?: string;
  node_type: string;
  difficulty_level?: string;
  subject?: string;
  domain?: string;
  topic_id?: string;
  attributes?: Record<string, any>;
  metadata?: Record<string, any>; // alias
}

export interface GraphEdge {
  id: string;
  source_node_id: string;     // backend field: source_node_id
  target_node_id: string;     // backend field: target_node_id
  source_id?: string;         // alias
  target_id?: string;         // alias
  relationship_type: string;
  weight: number;
  confidence?: number;
  required_mastery?: number;
}

export interface GraphVisualizationResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
  total_nodes?: number;
  total_edges?: number;
  truncated?: boolean;
  metadata?: Record<string, any>;
}

export interface PrerequisiteReadiness {
  concept_id: string;
  is_ready: boolean;
  readiness_score: number;
  blocking_prerequisites: string[];
  mastery_context: Record<string, number>;
}

export interface LearningSequenceResponse {
  sequence: string[];
  metadata?: Record<string, any>;
}

// ─── Teacher ─────────────────────────────────────────────────────────────────
export interface StudentOverview {
  student_id: string;
  student_name: string;
  overall_mastery: number;
  active_gaps_count: number;
  at_risk_status: string;
  recent_activity_date?: string;
}

export interface ClassAnalytics {
  total_students: number;
  average_mastery: number;
  at_risk_students: number;
  topics_needing_attention: { topic_name: string; student_count: number }[];
  gap_distribution: Record<string, number>;
}

// ─── Common ──────────────────────────────────────────────────────────────────
export interface SuccessResponse<T> {
  success: boolean;
  data: T;
  message?: string | null;
  meta?: Record<string, any>;
}

export interface PaginatedResponse<T> {
  success: boolean;
  data: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}
