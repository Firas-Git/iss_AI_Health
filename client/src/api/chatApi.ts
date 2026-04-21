// api/chatApi.ts — typed wrappers around the FastAPI /chat endpoints

import axios from 'axios';
import type { ChatResponse } from '../types/chat';

// Vite proxies /chat and /status → http://localhost:8000 in development
const api = axios.create({
  baseURL: '',
  headers: { 'Content-Type': 'application/json' },
  timeout: 60_000,   // LLM calls can take up to 60 s
});

// ── Chat ─────────────────────────────────────────────────────

export interface ChatRequest {
  query: string;
  session_id?: string;
  k?: number;
}

export async function sendMessage(request: ChatRequest): Promise<ChatResponse> {
  const { data } = await api.post<ChatResponse>('/chat', request);
  return data;
}

// ── History ──────────────────────────────────────────────────

export interface HistoryMessage {
  role: string;
  content: string;
}

export interface HistoryResponse {
  session_id: string;
  messages: HistoryMessage[];
  turn_count: number;
}

export async function getHistory(sessionId: string): Promise<HistoryResponse> {
  const { data } = await api.get<HistoryResponse>('/chat/history', {
    params: { session_id: sessionId },
  });
  return data;
}

export async function clearHistory(sessionId: string): Promise<void> {
  await api.delete('/chat/history', {
    params: { session_id: sessionId },
  });
}

// ── Status ───────────────────────────────────────────────────

export interface ApiStatus {
  index: {
    exists: boolean;
    total_chunks?: number;
    unique_sources?: number;
    languages?: Record<string, number>;
  };
  config: {
    llm_provider: string;
    llm_model: string;
    embedding_model: string;
    top_k: number;
    reranking_enabled: boolean;
  };
}

export async function getStatus(): Promise<ApiStatus> {
  const { data } = await api.get<ApiStatus>('/status');
  return data;
}
