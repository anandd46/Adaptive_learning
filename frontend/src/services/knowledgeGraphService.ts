/**
 * Knowledge Graph API service — endpoints verified against backend 2026-10-17.
 * Backend prefix: /knowledge-graph (hyphen, NOT underscore)
 * 
 * NOTE: Backend GraphVisualizationResponse uses:
 *   - nodes: { id, label, type, subject, domain, difficulty, status, mastery }
 *   - edges: { source, target, relationship, weight }
 * 
 * This service normalizes field names to match frontend GraphVisualizationResponse types:
 *   - node.type → node.node_type
 *   - node.difficulty → node.difficulty_level
 *   - edge.source → edge.source_node_id
 *   - edge.target → edge.target_node_id
 *   - edge.relationship → edge.relationship_type
 *   - edge.id is generated if missing
 */
import { apiClient } from './apiClient';
import {
  SuccessResponse,
  GraphVisualizationResponse,
  LearningSequenceResponse,
  PrerequisiteReadiness,
} from '@/types/api';

function normalizeGraph(raw: any): GraphVisualizationResponse {
  const nodes = (raw.nodes || []).map((n: any, i: number) => ({
    id: n.id || String(i),
    label: n.label || n.name || 'Unknown',
    name: n.name || n.label,
    description: n.description,
    node_type: n.node_type || n.type || 'CONCEPT',
    difficulty_level: n.difficulty_level || n.difficulty,
    subject: n.subject,
    domain: n.domain,
    topic_id: n.topic_id,
    attributes: n.attributes,
    metadata: n.metadata,
  }));

  const edges = (raw.edges || []).map((e: any, i: number) => ({
    id: e.id || `edge-${i}`,
    source_node_id: e.source_node_id || e.source_id || e.source || '',
    target_node_id: e.target_node_id || e.target_id || e.target || '',
    source_id: e.source_id || e.source_node_id || e.source || '',
    target_id: e.target_id || e.target_node_id || e.target || '',
    relationship_type: e.relationship_type || e.relationship || 'related',
    weight: e.weight ?? 1.0,
    confidence: e.confidence,
    required_mastery: e.required_mastery,
  }));

  return {
    nodes,
    edges,
    total_nodes: raw.total_nodes ?? nodes.length,
    total_edges: raw.total_edges ?? edges.length,
    truncated: raw.truncated ?? false,
    metadata: raw.metadata,
  };
}

export const knowledgeGraphService = {
  // GET /knowledge-graph/graph → GraphVisualizationResponse
  async getGraph(): Promise<GraphVisualizationResponse> {
    const response = await apiClient.get<SuccessResponse<any>>('/knowledge-graph/graph');
    return normalizeGraph(response.data.data);
  },

  // GET /knowledge-graph/concepts → ConceptListResponse
  async getConcepts(params?: { node_type?: string; subject?: string }) {
    const response = await apiClient.get<SuccessResponse<any>>('/knowledge-graph/concepts', { params });
    return response.data.data;
  },

  // POST /knowledge-graph/sequence → LearningSequenceResponse
  async getLearningSequence(conceptIds: string[]): Promise<LearningSequenceResponse> {
    const response = await apiClient.post<SuccessResponse<LearningSequenceResponse>>(
      '/knowledge-graph/sequence',
      { concept_ids: conceptIds }
    );
    return response.data.data;
  },

  // GET /knowledge-graph/students/me/concepts/{id}/readiness
  async getPrerequisiteReadiness(conceptId: string): Promise<PrerequisiteReadiness> {
    const response = await apiClient.get<SuccessResponse<PrerequisiteReadiness>>(
      `/knowledge-graph/students/me/concepts/${conceptId}/readiness`
    );
    return response.data.data;
  },

  // GET /knowledge-graph/concepts/{id}/prerequisites
  async getConceptPrerequisites(conceptId: string) {
    const response = await apiClient.get<SuccessResponse<any>>(
      `/knowledge-graph/concepts/${conceptId}/prerequisites`
    );
    return response.data.data;
  },
};
