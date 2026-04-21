// components/ChatInput.tsx — query input bar with send button and example queries

import { useState, useRef, useEffect, type KeyboardEvent } from 'react';
import type { Language } from '../types/chat';

interface ChatInputProps {
  onSubmit: (query: string) => void;
  isLoading: boolean;
  language: Language;
}

const EXAMPLE_QUERIES: Record<Language, string[]> = {
  fr: [
    "Quels sont les délais de déclaration d'un accident du travail ?",
    "Quelles sont les obligations de l'employeur en matière de SST ?",
    "Qu'est-ce que la convention OIT n°155 ?",
  ],
  ar: [
    "ما هي آجال الإعلان عن حوادث الشغل؟",
    "ما هي التزامات صاحب العمل في مجال السلامة والصحة المهنية؟",
    "ما هو مضمون اتفاقية منظمة العمل الدولية رقم 155؟",
  ],
};

const PLACEHOLDERS: Record<Language, string> = {
  fr: "Posez votre question sur la réglementation SST en Tunisie…",
  ar: "اكتب سؤالك حول تنظيم السلامة والصحة المهنية في تونس…",
};

const SEND_LABELS: Record<Language, string> = {
  fr: "Envoyer",
  ar: "إرسال",
};

export function ChatInput({ onSubmit, isLoading, language }: ChatInputProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const isAr = language === 'ar';

  // Auto-resize textarea as content grows
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`;
    }
  }, [value]);

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed || isLoading) return;
    onSubmit(trimmed);
    setValue('');
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleExample = (q: string) => {
    setValue(q);
    textareaRef.current?.focus();
  };

  const examples = EXAMPLE_QUERIES[language];

  return (
    <div className="input-area">
      {/* Example queries — shown when input is empty */}
      {!value && (
        <div className="examples" dir={isAr ? 'rtl' : 'ltr'}>
          {examples.map((q, i) => (
            <button
              key={i}
              className="example-chip"
              onClick={() => handleExample(q)}
              disabled={isLoading}
            >
              {q}
            </button>
          ))}
        </div>
      )}

      {/* Input row */}
      <div className="input-row" dir={isAr ? 'rtl' : 'ltr'}>
        <textarea
          ref={textareaRef}
          className="chat-textarea"
          value={value}
          onChange={e => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={PLACEHOLDERS[language]}
          disabled={isLoading}
          rows={1}
          dir={isAr ? 'rtl' : 'ltr'}
          aria-label={PLACEHOLDERS[language]}
        />
        <button
          className="send-btn"
          onClick={handleSend}
          disabled={!value.trim() || isLoading}
          aria-label={SEND_LABELS[language]}
        >
          {isLoading ? (
            <span className="send-spinner" />
          ) : (
            <span>{isAr ? '↩' : '↵'}</span>
          )}
        </button>
      </div>

      <p className="input-hint">
        {isAr
          ? 'Shift+Enter لسطر جديد · يجيب فقط من المصادر الرسمية'
          : 'Shift+Entrée pour un retour à la ligne · Répond uniquement depuis les sources officielles'}
      </p>
    </div>
  );
}
