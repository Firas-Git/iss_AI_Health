// types/chat.ts — shared TypeScript interfaces for the chat system

export interface Citation {
  ref: string;        // "[1]"
  source: string;     // "code_travail.pdf"
  page: number;
  language: string;   // "fr" | "ar"
  score: number;      // cosine similarity
  excerpt: string;    // first 300 chars of the passage
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  query: string;
  session_id: string;
  model: string;
  usage: Usage;
  language: string;
  timestamp: string;
  error: string | null;
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  language?: string;
  timestamp: string;
  isLoading?: boolean;
  error?: string | null;
}

export type Language = 'fr' | 'ar';
