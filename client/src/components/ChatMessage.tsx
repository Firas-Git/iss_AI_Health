// components/ChatMessage.tsx — single message bubble (user or assistant)

import { CitationsPanel } from './CitationsPanel';
import type { Message, Language } from '../types/chat';

interface ChatMessageProps {
  message: Message;
  language: Language;
}

function LoadingDots() {
  return (
    <span className="loading-dots" aria-label="Chargement…">
      <span />
      <span />
      <span />
    </span>
  );
}

export function ChatMessage({ message, language }: ChatMessageProps) {
  const isUser = message.role === 'user';
  const isAr = language === 'ar';
  // The message text itself may be Arabic regardless of UI language
  const textDir = message.language === 'ar' ? 'rtl' : 'ltr';

  return (
    <div className={`message-row message-row--${message.role}`}>
      {/* Avatar */}
      <div className={`avatar avatar--${message.role}`}>
        {isUser ? '👤' : '⚕'}
      </div>

      {/* Bubble */}
      <div className={`bubble bubble--${message.role}`}>
        {/* Content */}
        {message.isLoading ? (
          <LoadingDots />
        ) : message.error && !message.content ? (
          <span className="bubble-error">
            {isAr ? '⚠ حدث خطأ: ' : '⚠ Erreur : '}
            {message.error}
          </span>
        ) : (
          <>
            <p className="bubble-text" dir={textDir}>
              {message.content}
            </p>
            {message.error && (
              <p className="bubble-soft-error">
                ⚠ {message.error}
              </p>
            )}
          </>
        )}

        {/* Citations (assistant only) */}
        {!isUser && !message.isLoading && message.citations && message.citations.length > 0 && (
          <CitationsPanel citations={message.citations} language={language} />
        )}

        {/* Timestamp */}
        {!message.isLoading && (
          <span className="bubble-time">
            {new Date(message.timestamp).toLocaleTimeString(
              isAr ? 'ar-TN' : 'fr-TN',
              { hour: '2-digit', minute: '2-digit' }
            )}
          </span>
        )}
      </div>
    </div>
  );
}
