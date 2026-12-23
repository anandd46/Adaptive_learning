/**
 * AI Tutor service — verified against backend 2026-10-23.
 * POST /tutor/chat requires: { message: string, topic: string, conversation_id?: string }
 * topic is REQUIRED as string by the backend schema.
 * The backend uses mock provider when LLM_PROVIDER/API keys not configured.
 */
import { apiClient } from './apiClient';

export interface TutorMessage {
  id?: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  citations?: Array<{
    document_id: string;
    score: number;
    title: string;
    excerpt?: string;
  }>;
  context_sufficient?: boolean;
}

export interface TutorChatResponse {
  conversation_id: string;
  reply: string;
  llm?: { provider: string; model: string };
  citations?: TutorMessage['citations'];
  context_sufficient?: boolean;
}

export interface Conversation {
  id: string;
  student_id?: string;
  conversation_type?: string;  // backend field (maps to title)
  title?: string;              // used for display
  topic_id?: string | null;
  message_count?: number;
  created_at: string;
  updated_at?: string;
  ended_at?: string | null;
  messages: TutorMessage[];
}

export const tutorService = {
  // POST /tutor/chat — 'topic' is required string field (use 'General' for general questions)
  async chat(
    conversationId: string | null,
    message: string,
    topic: string = 'General',
  ): Promise<TutorChatResponse> {
    const response = await apiClient.post<TutorChatResponse>('/tutor/chat', {
      conversation_id: conversationId || undefined,
      message,
      topic: topic && topic.trim() ? topic.trim() : 'General',  // never send empty string
    });
    return response.data;
  },

  async getConversations(): Promise<Conversation[]> {
    const response = await apiClient.get<{ success: boolean; data: Conversation[]; total: number }>('/tutor/conversations');
    const items = response.data?.data ?? [];
    // Normalize: map conversation_type to title
    return items.map((c: any) => ({
      ...c,
      title: c.title || c.conversation_type || 'Conversation',
      messages: c.messages || [],
    }));
  },

  async getConversation(conversationId: string): Promise<Conversation> {
    const response = await apiClient.get<Conversation>(`/tutor/conversations/${conversationId}`);
    // Backend ConversationResponse has messages as MessageResponse[] with role/content fields
    const conv = response.data;
    // Normalize messages field — backend sends MessageResponse[] but Conversation expects TutorMessage[]
    return {
      ...conv,
      title: (conv as any).conversation_type || 'Conversation',
      messages: (conv.messages || []).map((m: any) => ({
        id: m.id,
        role: m.role as 'user' | 'assistant',
        content: m.content,
        timestamp: m.created_at,
        citations: m.citations || [],
        context_sufficient: m.context_sufficient,
      })),
    };
  },
};
