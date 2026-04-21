// components/Header.tsx — top navigation bar with language toggle and clear button

import type { Language } from '../types/chat';

interface HeaderProps {
  language: Language;
  onLanguageChange: (lang: Language) => void;
  onClear: () => void;
  messageCount: number;
}

export function Header({ language, onLanguageChange, onClear, messageCount }: HeaderProps) {
  const isAr = language === 'ar';

  return (
    <header className="header">
      <div className="header-brand">
        <div className="header-logo">⚕</div>
        <div className="header-titles">
          <span className="header-title">
            {isAr ? 'المساعد التنظيمي للسلامة المهنية' : 'Assistant Réglementaire SST'}
          </span>
          <span className="header-subtitle">
            {isAr ? 'الجمعية التونسية لطب الشغل' : 'Société Tunisienne de Médecine du Travail'}
          </span>
        </div>
      </div>

      <div className="header-actions">
        {/* Language toggle */}
        <div className="lang-toggle">
          <button
            className={`lang-btn ${language === 'fr' ? 'lang-btn--active' : ''}`}
            onClick={() => onLanguageChange('fr')}
            title="Français"
          >
            FR
          </button>
          <button
            className={`lang-btn ${language === 'ar' ? 'lang-btn--active' : ''}`}
            onClick={() => onLanguageChange('ar')}
            title="العربية"
          >
            ع
          </button>
        </div>

        {/* Clear conversation */}
        {messageCount > 0 && (
          <button className="clear-btn" onClick={onClear} title={isAr ? 'مسح المحادثة' : 'Effacer la conversation'}>
            {isAr ? 'مسح' : 'Effacer'}
          </button>
        )}
      </div>
    </header>
  );
}
