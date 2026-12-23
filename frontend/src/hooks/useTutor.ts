import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { tutorService } from '@/services/tutorService';

export function useConversations() {
  return useQuery({
    queryKey: ['tutor-conversations'],
    queryFn: () => tutorService.getConversations(),
  });
}

export function useConversation(conversationId: string | null) {
  return useQuery({
    queryKey: ['tutor-conversation', conversationId],
    queryFn: () => tutorService.getConversation(conversationId!),
    enabled: !!conversationId,
  });
}

export function useChat() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ conversationId, message, topic = '' }: { conversationId: string | null, message: string, topic?: string }) => 
      tutorService.chat(conversationId, message, topic),
    onSuccess: (data) => {
      // Invalidate both lists and specific conversations
      queryClient.invalidateQueries({ queryKey: ['tutor-conversations'] });
      if (data.conversation_id) {
        queryClient.invalidateQueries({ queryKey: ['tutor-conversation', data.conversation_id] });
      }
    }
  });
}
