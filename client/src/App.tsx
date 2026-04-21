import { useEffect, useRef, useState } from 'react';
import { Header } from './components/Header';
import { ChatMessage } from './components/ChatMessage';
import { ChatInput } from './components/ChatInput';
import { useChat } from './hooks/useChat';
import { getStatus } from './api/chatApi';
import type { Language } from './types/chat';
import './App.css';

function WelcomeBanner({ language }: { language: Language }) {
  const isAr = language === 'ar';
  return (
    <div className="welcome" dir={isAr ? 'rtl' : 'ltr'}>
      <div className="welcome-icon">⚕</div>
      <h2 className="welcome-title">
        {isAr
          ? 'مرحباً بك في المساعد التنظيمي للسلامة المهنية'
          : 'Bienvenue dans l\'Assistant Réglementaire SST'}
      </h2>
      <p className="welcome-desc">
        {isAr
          ? 'اطرح أسئلتك حول تشريعات السلامة والصحة المهنية التونسية والدولية'
          : 'Posez vos questions sur la réglementation tunisienne et internationale en santé et sécurité au travail'}
      </p>
      <div className="welcome-sources">
        <span>📋 JORT</span>
        <span>⚖️ Code du Travail</span>
        <span>🌍 OIT / ILO</span>
        <span>🏥 OMS / WHO</span>
      </div>
    </div>
  );
}

function StatusBadge({ language }: { language: Language }) {
  const [status, setStatus] = useState<'checking' | 'ready' | 'no-index' | 'offline'>('checking');

  useEffect(() => {
    getStatus()
      .then(s => setStatus(s.index.exists ? 'ready' : 'no-index'))
      .catch(() => setStatus('offline'));
  }, []);

  const labels: Record<typeof status, Record<Language, string>> = {
    checking:  { fr: 'Connexion…',            ar: 'جارٍ الاتصال…' },
    ready:     { fr: 'Index prêt',            ar: 'الفهرس جاهز' },
    'no-index':{ fr: 'Index non construit',   ar: 'الفهرس غير مبني' },
    offline:   { fr: 'Serveur hors ligne',    ar: 'الخادم غير متاح' },
  };

  return (
    <div className={`status-badge status-badge--${status}`}>
      <span className="status-dot" />
      <span>{labels[status][language]}</span>
    </div>
  );
}

export default function App() {
  const [language, setLanguage] = useState<Language>('fr');
  const { messages, isLoading, submit, clear } = useChat(language);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to latest message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const isAr = language === 'ar';

  return (
    <div className="app" dir={isAr ? 'rtl' : 'ltr'}>
      <Header
        language={language}
        onLanguageChange={setLanguage}
        onClear={clear}
        messageCount={messages.length}
      />

      <div className="status-row">
        <StatusBadge language={language} />
      </div>

      <main className="chat-main">
        {messages.length === 0 ? (
          <WelcomeBanner language={language} />
        ) : (
          <div className="messages-list">
            {messages.map(msg => (
              <ChatMessage key={msg.id} message={msg} language={language} />
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </main>

      <footer className="chat-footer">
        <ChatInput
          onSubmit={submit}
          isLoading={isLoading}
          language={language}
        />
      </footer>
    </div>
  );
}
