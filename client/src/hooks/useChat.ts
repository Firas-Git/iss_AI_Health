// hooks/useChat.ts — manages message state, session, and API calls

import { useState, useCallback, useRef } from 'react';
import { sendMessage, clearHistory } from '../api/chatApi';
import type { Message, Language } from '../types/chat';

const SESSION_ID = `stmt-session-${Date.now()}`;

function makeId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

export function useChat(_language: Language) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const addMessage = useCallback((msg: Message) => {
    setMessages(prev => [...prev, msg]);
  }, []);

  const updateLastAssistant = useCallback((patch: Partial<Message>) => {
    setMessages(prev => {
      const copy = [...prev];
      const lastIdx = copy.map(m => m.role).lastIndexOf('assistant');
      if (lastIdx !== -1) copy[lastIdx] = { ...copy[lastIdx], ...patch };
      return copy;
    });
  }, []);

  const submit = useCallback(async (query: string) => {
    if (!query.trim() || isLoading) return;

    // 1. Add user bubble immediately
    addMessage({
      id: makeId(),
      role: 'user',
      content: query,
      timestamp: new Date().toISOString(),
    });

    // 2. Add a loading placeholder for the assistant
    const loadingId = makeId();
    addMessage({
      id: loadingId,
      role: 'assistant',
      content: '',
      timestamp: new Date().toISOString(),
      isLoading: true,
    });

    setIsLoading(true);
    abortRef.current = new AbortController();

    try {
      const response = await sendMessage({
        query,
        session_id: SESSION_ID,
      });

      updateLastAssistant({
        content: response.answer,
        citations: response.citations,
        language: response.language,
        timestamp: response.timestamp,
        isLoading: false,
        error: response.error,
      });
    } catch (err: any) {
      const errMsg =
        err?.response?.data?.detail ||
        err?.message ||
        'Erreur de connexion au serveur.';

      updateLastAssistant({
        content: '',
        isLoading: false,
        error: errMsg,
      });
    } finally {
      setIsLoading(false);
    }
  }, [isLoading, addMessage, updateLastAssistant]);

  const clear = useCallback(async () => {
    setMessages([]);
    await clearHistory(SESSION_ID).catch(() => {});
  }, []);

  return { messages, isLoading, submit, clear };
}
