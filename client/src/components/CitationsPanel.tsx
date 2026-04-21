// components/CitationsPanel.tsx — collapsible list of regulatory source citations

import { useState } from 'react';
import type { Citation, Language } from '../types/chat';

interface CitationsPanelProps {
  citations: Citation[];
  language: Language;
}

export function CitationsPanel({ citations, language }: CitationsPanelProps) {
  const [open, setOpen] = useState(false);
  const isAr = language === 'ar';

  if (!citations || citations.length === 0) return null;

  const label = isAr
    ? `المصادر (${citations.length})`
    : `Sources (${citations.length})`;

  return (
    <div className="citations-panel">
      <button
        className="citations-toggle"
        onClick={() => setOpen(o => !o)}
        aria-expanded={open}
      >
        <span className="citations-icon">📄</span>
        <span>{label}</span>
        <span className={`citations-chevron ${open ? 'citations-chevron--open' : ''}`}>▾</span>
      </button>

      {open && (
        <ul className="citations-list">
          {citations.map(c => (
            <li key={c.ref} className="citation-item">
              <div className="citation-header">
                <span className="citation-ref">{c.ref}</span>
                <span className="citation-source">{c.source}</span>
                <span className="citation-page">
                  {isAr ? `صفحة ${c.page}` : `p. ${c.page}`}
                </span>
                <span className={`citation-lang citation-lang--${c.language}`}>
                  {c.language.toUpperCase()}
                </span>
                <span className="citation-score">{(c.score * 100).toFixed(0)}%</span>
              </div>
              <p className="citation-excerpt" dir={c.language === 'ar' ? 'rtl' : 'ltr'}>
                {c.excerpt}
              </p>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
