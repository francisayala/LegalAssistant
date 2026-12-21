import type { RetrievedArticle } from "../types/legal";

interface SourcesPanelProps {
  articles: RetrievedArticle[];
}

export function SourcesPanel({ articles }: SourcesPanelProps) {
  return (
    <aside className="sources-pane">
      <div className="sources-header">
        <div>
          <span className="section-eyebrow">RETRIEVAL SYSTEM</span>
          <h2>Fuentes jurídicas</h2>
          <p>Documentación recuperada por el sistema</p>
        </div>

        <span className="sources-count">{articles.length}</span>
      </div>

      <div className="sources-content">
        {articles.length === 0 ? (
          <div className="empty-sources">
            <div className="empty-icon">⌕</div>

            <h3>Sin fuentes recuperadas</h3>

            <p>
              Cuando realices una consulta, aquí aparecerán los artículos
              jurídicos utilizados para generar la respuesta.
            </p>

            <span className="empty-footer">DOCUMENT RETRIEVAL</span>
          </div>
        ) : (
          articles.map((art) => (
            <article key={art.id} className="source-card">
              <div className="source-card-header">
                <span className="source-type">LEGISLACIÓN RUSA</span>

                <span className="source-score">
                  {(art.score * 100).toFixed(1)}%
                </span>
              </div>

              <h3>{art.law}</h3>

              <div className="source-article">
                {art.article}
                {art.part && ` · ${art.part}`}
              </div>

              <div className="source-meta">
                <span>{art.structuralPath}</span>
                <span>Vigente desde: {art.validFrom}</span>
              </div>

              <div className="source-text">
                <span className="source-language">ORIGINAL · RU</span>
                <p>{art.originalTextRu}</p>
              </div>

              <a
                className="source-link"
                href={art.sourceUrl}
                target="_blank"
                rel="noopener noreferrer"
              >
                Consultar fuente oficial
                <span aria-hidden="true"> ↗</span>
              </a>
            </article>
          ))
        )}
      </div>
    </aside>
  );
}
