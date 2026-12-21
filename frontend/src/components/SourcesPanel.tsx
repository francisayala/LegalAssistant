import { useEffect, useRef } from "react";
import type { LegalArticle } from "../types/legal";

interface Props {
  articles: LegalArticle[];
  activeId: string | null;
  onSelect: (id: string) => void;
}

export function SourcesPanel({ articles, activeId, onSelect }: Props) {
  const refs = useRef<Record<string, HTMLElement | null>>({});

  useEffect(() => {
    if (activeId)
      refs.current[activeId]?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
  }, [activeId]);

  return (
    <aside className="sources" aria-label="Fuentes jurídicas">
      <header className="sources-head">
        <h2>Fuentes jurídicas</h2>
        <span className="count">{articles.length}</span>
      </header>

      {articles.length === 0 ? (
        <p className="sources-empty">
          Aquí verás los artículos en los que se apoya cada respuesta, con la
          fecha de su redacción.
        </p>
      ) : (
        <ol className="sources-list">
          {articles.map((a, i) => (
            <li
              key={a.id}
              ref={(el) => {
                refs.current[a.id] = el;
              }}
              className={`source ${activeId === a.id ? "is-active" : ""}`}
            >
              <button type="button" onClick={() => onSelect(a.id)}>
                <span className="source-n">{i + 1}</span>
                <span className="source-ref">
                  {a.law} <b>{a.article}</b>
                </span>
                <span className="source-title">{a.title}</span>
                <span className="source-excerpt">{a.excerpt}</span>
                <span className="source-foot">
                  <span>Redacción del {a.versionDate}</span>
                  <span
                    className="bar"
                    title={`Relevancia ${Math.round(a.score * 100)}%`}
                  >
                    <i style={{ width: `${Math.round(a.score * 100)}%` }} />
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </aside>
  );
}
