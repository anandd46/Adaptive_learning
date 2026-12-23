import React, { useState, useRef, useEffect } from 'react';
import { useChat, useConversation, useConversations } from '@/hooks/useTutor';
import { TutorMessage } from '@/services/tutorService';
import { Send, Bot, User, Loader2, FileText, AlertCircle, BookOpen } from 'lucide-react';

export default function TutorPage() {
  const [activeId, setActiveId] = useState<string | null>(null);
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<TutorMessage[]>([]);

  const { data: conversations, isLoading: isLoadingConvos } = useConversations();
  const { data: activeConvo, isLoading: isLoadingMessages } = useConversation(activeId);
  const { mutate: sendMessage, isPending } = useChat();

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Sync messages when active conversation data is loaded
  useEffect(() => {
    if (activeConvo?.messages) {
      setMessages(activeConvo.messages);
    } else if (!activeId) {
      setMessages([]);
    }
  }, [activeConvo, activeId]);

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isPending]);

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isPending) return;

    // Optimistically show user message immediately
    const userMsg: TutorMessage = {
      role: 'user',
      content: trimmed,
      timestamp: new Date().toISOString(),
    };
    setMessages(prev => [...prev, userMsg]);
    setInput('');

    sendMessage(
      { conversationId: activeId, message: trimmed, topic: 'General' },
      {
        onSuccess: (data) => {
          if (!activeId && data.conversation_id) {
            setActiveId(data.conversation_id);
          }
          const assistantMsg: TutorMessage = {
            role: 'assistant',
            content: data.reply,
            timestamp: new Date().toISOString(),
            citations: data.citations,
            context_sufficient: data.context_sufficient,
          };
          setMessages(prev => [...prev, assistantMsg]);
        },
        onError: () => {
          const errorMsg: TutorMessage = {
            role: 'assistant',
            content: 'Sorry, I encountered an error communicating with the AI Tutor. Please try again.',
            timestamp: new Date().toISOString(),
          };
          setMessages(prev => [...prev, errorMsg]);
        },
      }
    );
  };

  const handleNewChat = () => {
    setActiveId(null);
    setMessages([]);
    setInput('');
  };

  return (
    <div className="flex h-[calc(100vh-64px)] max-w-7xl mx-auto border-x border-surface-700 bg-surface-950">
      {/* Sidebar: Conversation List */}
      <div className="w-64 border-r border-surface-700 bg-surface-900 flex flex-col">
        <div className="p-4 border-b border-surface-700">
          <button 
            onClick={handleNewChat}
            className="btn-primary w-full py-2 text-sm flex justify-center items-center gap-2"
          >
            <Bot size={16} /> New Chat
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {isLoadingConvos ? (
             <div className="flex justify-center p-4"><Loader2 className="animate-spin text-slate-500 w-5 h-5" /></div>
          ) : conversations?.map(c => (
            <button
              key={c.id}
              onClick={() => setActiveId(c.id)}
              className={`w-full text-left px-3 py-2 rounded-lg text-sm truncate transition-colors ${
                activeId === c.id ? 'bg-primary-500/20 text-primary-300' : 'text-slate-300 hover:bg-surface-800'
              }`}
            >
              {c.title || 'Conversation'}
            </button>
          ))}
        </div>
      </div>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col bg-surface-950">
        {/* Header */}
        <div className="h-14 border-b border-surface-700 flex items-center px-6 bg-surface-900">
          <h2 className="font-semibold text-slate-100 flex items-center gap-2">
            <Bot className="text-primary-400" size={20} /> AI Tutor
          </h2>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {messages.length === 0 && !isPending && (
            <div className="h-full flex flex-col items-center justify-center text-slate-500">
              <Bot size={48} className="text-slate-700 mb-4" />
              <p>Start a new conversation with your AI Tutor.</p>
              <p className="text-sm">Ask questions, request hints, or get explanations grounded in course materials.</p>
            </div>
          )}

          {activeId && isLoadingMessages && messages.length === 0 ? (
             <div className="flex justify-center p-8"><Loader2 className="animate-spin text-primary-500" /></div>
          ) : (
            messages.map((msg, i) => {
              const isUser = msg.role === 'user';
              return (
                <div key={i} className={`flex gap-4 max-w-3xl mx-auto ${isUser ? 'flex-row-reverse' : ''}`}>
                  <div className={`w-8 h-8 rounded-lg shrink-0 flex items-center justify-center ${isUser ? 'bg-primary-600' : 'bg-accent-600'}`}>
                    {isUser ? <User size={16} className="text-white" /> : <Bot size={16} className="text-white" />}
                  </div>
                  
                  <div className={`flex flex-col gap-2 ${isUser ? 'items-end' : 'items-start'} max-w-[80%]`}>
                    <div className={`p-4 rounded-xl text-sm leading-relaxed shadow-sm whitespace-pre-wrap ${
                      isUser ? 'bg-primary-500 text-white rounded-tr-none' : 'bg-surface-800 text-slate-200 border border-surface-700 rounded-tl-none'
                    }`}>
                      {msg.content}
                    </div>

                    {/* Insufficient Context Warning */}
                    {!isUser && msg.context_sufficient === false && (
                       <div className="flex items-center gap-1.5 text-xs text-warning-400 bg-warning-500/10 px-2.5 py-1.5 rounded-md border border-warning-500/20">
                         <AlertCircle size={14} />
                         <span>I couldn't find enough information in the available course materials to answer this reliably.</span>
                       </div>
                    )}

                    {/* RAG Citations */}
                    {!isUser && msg.citations && msg.citations.length > 0 && (
                      <div className="mt-2 space-y-1">
                        <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-1 flex items-center gap-1">
                          <BookOpen size={12} /> Sources
                        </p>
                        {msg.citations.map((cite, idx) => (
                          <div key={idx} className="flex items-start gap-2 text-xs bg-surface-900 border border-surface-700 p-2 rounded w-full max-w-sm">
                            <FileText size={14} className="text-accent-500 mt-0.5 shrink-0" />
                            <div className="min-w-0">
                              <p className="font-medium text-slate-300 truncate">{cite.title}</p>
                              {cite.excerpt && <p className="text-slate-500 mt-1 line-clamp-2 italic">"{cite.excerpt}"</p>}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {isPending && (
            <div className="flex gap-4 max-w-3xl mx-auto">
               <div className="w-8 h-8 rounded-lg shrink-0 flex items-center justify-center bg-accent-600">
                  <Bot size={16} className="text-white" />
               </div>
               <div className="bg-surface-800 border border-surface-700 rounded-xl rounded-tl-none p-4 flex items-center gap-2">
                 <Loader2 className="animate-spin text-slate-400 w-4 h-4" />
                 <span className="text-sm text-slate-400">Thinking...</span>
               </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Area */}
        <div className="p-4 bg-surface-900 border-t border-surface-700">
          <form onSubmit={handleSend} className="max-w-3xl mx-auto relative">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isPending}
              placeholder="Ask the AI Tutor a question..."
              className="w-full bg-surface-950 border border-surface-700 rounded-xl pl-4 pr-12 py-3.5 text-sm text-slate-200 focus:outline-none focus:border-primary-500 focus:ring-1 focus:ring-primary-500 disabled:opacity-50"
            />
            <button
              type="submit"
              disabled={!input.trim() || isPending}
              className="absolute right-2 top-2 bottom-2 aspect-square flex items-center justify-center rounded-lg bg-primary-600 text-white hover:bg-primary-500 disabled:opacity-50 disabled:hover:bg-primary-600 transition-colors"
            >
              <Send size={16} />
            </button>
          </form>
          <div className="max-w-3xl mx-auto text-center mt-2">
            <p className="text-[10px] text-slate-500">AI Tutor uses context from your course materials to ground its answers.</p>
          </div>
        </div>
      </div>
    </div>
  );
}
