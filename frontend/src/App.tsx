import { useEffect, useState } from "react";
import type { SyntheticEvent } from "react";
import { SourcesPanel } from "./components/SourcesPanel";
import { Sidebar, type ChatHistoryItem } from "./components/Sidebar";
import type { Language, LegalQueryResponse, SystemMode } from "./types/legal";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const HISTORY_KEY = "russian-legal-assistant-history";

type Theme = "dark" | "light";

export function App() {
  const [question, setQuestion] = useState("");
  const [language, setLanguage] = useState<Language>("es");
  const [systemMode, setSystemMode] = useState<SystemMode>("D");
  const [referenceDate, setReferenceDate] = useState("2026-12-20");
  const [theme, setTheme] = useState<Theme>("dark");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<LegalQueryResponse | null>(null);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);

  const [chats, setChats] = useState<ChatHistoryItem[]>(() => {
    try {
      const stored = localStorage.getItem(HISTORY_KEY);
      return stored ? (JSON.parse(stored) as ChatHistoryItem[]) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(chats));
  }, [chats]);

  async function handleSubmit(e: SyntheticEvent<HTMLFormElement>) {
    e.preventDefault();

    if (!question.trim()) {
      setError("Escribe una pregunta jurídica antes de realizar la consulta.");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_URL}/api/query`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question,
          language,
          jurisdiction: "RU",
          systemMode,
          referenceDate,
        }),
      });

      if (!response.ok) {
        throw new Error(`Error del servidor (${response.status})`);
      }

      const data: LegalQueryResponse = await response.json();

      setResult(data);

      const newChat: ChatHistoryItem = {
        id:
          typeof crypto !== "undefined" && crypto.randomUUID
            ? crypto.randomUUID()
            : String(Date.now()),
        title:
          question.trim().length > 42
            ? `${question.trim().slice(0, 42)}...`
            : question.trim(),
        question: question.trim(),
        result: data,
        pinned: false,
        updatedAt: new Date().toISOString(),
      };

      setChats((current) => [newChat, ...current]);
      setActiveChatId(newChat.id);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "No se pudo conectar con el backend FastAPI.",
      );
    } finally {
      setLoading(false);
    }
  }

  function handleSelectChat(chat: ChatHistoryItem) {
    setQuestion(chat.question);
    setResult(chat.result);
    setActiveChatId(chat.id);
    setError(null);
  }

  function handleTogglePin(id: string) {
    setChats((current) =>
      current.map((chat) =>
        chat.id === id ? { ...chat, pinned: !chat.pinned } : chat,
      ),
    );
  }

  return (
    <div
      className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}
      data-theme={theme}
    >
      <Sidebar
        chats={chats}
        activeChatId={activeChatId}
        collapsed={sidebarCollapsed}
        theme={theme}
        onSelectChat={handleSelectChat}
        onTogglePin={handleTogglePin}
        onToggleCollapsed={() => setSidebarCollapsed((current) => !current)}
        onToggleTheme={() =>
          setTheme((current) => (current === "dark" ? "light" : "dark"))
        }
      />

      <main className="main-pane">
        {/* HEADER */}
        <header className="header">
          <div className="brand-row">
            <div className="brand-icon" aria-hidden="true">
              ⚖
            </div>

            <div className="brand-copy">
              <span className="brand-label">LEGAL INTELLIGENCE PLATFORM</span>
              <h1>Russian Legal Assistant</h1>
              <p>
                Asistente jurídico inteligente · Legislación migratoria rusa
              </p>
            </div>

            <button
              type="button"
              className="theme-toggle"
              onClick={() =>
                setTheme((current) => (current === "dark" ? "light" : "dark"))
              }
              aria-label={
                theme === "dark"
                  ? "Cambiar a tema claro"
                  : "Cambiar a tema oscuro"
              }
              title={
                theme === "dark"
                  ? "Cambiar a tema claro"
                  : "Cambiar a tema oscuro"
              }
            >
              {theme === "dark" ? "☀" : "☾"}
            </button>
          </div>

          <div className="header-footer">
            <span>115-ФЗ · 109-ФЗ · 114-ФЗ</span>
            <span className="header-divider">/</span>
            <span>Hybrid RAG + QLoRA</span>
            <span className="header-divider">/</span>
            <span>Jurisdicción RU</span>
          </div>
        </header>

        {/* QUERY PANEL */}
        <section className="query-section">
          <div className="section-heading">
            <div>
              <span className="section-eyebrow">LEGAL RESEARCH</span>
              <h2>Nueva consulta</h2>
              <p>Formula una pregunta sobre la legislación rusa.</p>
            </div>

            <span className="jurisdiction-tag">
              <span className="status-dot" />
              Rusia
            </span>
          </div>

          <form className="query-form" onSubmit={handleSubmit} noValidate>
            <div className="controls-grid">
              <label className="field">
                <span>Idioma de respuesta</span>
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as Language)}
                >
                  <option value="es">Español (ES)</option>
                  <option value="ru">Русский (RU)</option>
                  <option value="en">English (EN)</option>
                </select>
              </label>

              <label className="field">
                <span>Sistema de IA</span>
                <select
                  value={systemMode}
                  onChange={(e) => setSystemMode(e.target.value as SystemMode)}
                >
                  <option value="A">A — Base (sin RAG)</option>
                  <option value="B">B — Base + Hybrid RAG</option>
                  <option value="C">C — QLoRA (sin contexto)</option>
                  <option value="D">D — QLoRA + Hybrid RAG</option>
                  <option value="E">E — D + Traducción a RU</option>
                </select>
              </label>

              <label className="field">
                <span>Fecha de referencia</span>
                <input
                  type="date"
                  value={referenceDate}
                  onChange={(e) => setReferenceDate(e.target.value)}
                />
              </label>
            </div>

            <div className="question-field">
              <label htmlFor="legal-question">Tu pregunta jurídica</label>

              <textarea
                id="legal-question"
                className="prompt-box"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ej.: ¿Qué plazo tiene un ciudadano extranjero para registrarse tras entrar en Rusia?"
                required
              />

              <span className="input-hint">
                Puedes formular tu consulta en español, ruso o inglés.
              </span>
            </div>

            <div className="actions-row">
              <button
                className="submit-btn"
                type="submit"
                disabled={loading || !question.trim()}
              >
                {loading ? (
                  <>
                    <span className="button-spinner" />
                    Analizando consulta...
                  </>
                ) : (
                  <>
                    <span aria-hidden="true">➤</span>
                    Consultar legislación
                  </>
                )}
              </button>

              <span className="backend-hint">
                <span className="status-dot" />
                API: localhost:8000
              </span>
            </div>
          </form>
        </section>

        {/* ERROR */}
        {error && (
          <div className="error-card" role="alert">
            <strong>Error en la consulta</strong>
            <p>{error}</p>
          </div>
        )}

        {/* AI RESPONSE */}
        {result && (
          <section className="result-card">
            <div className="result-heading">
              <div>
                <span className="section-eyebrow">AI ANALYSIS</span>
                <h2>Respuesta jurídica</h2>
              </div>

              <span className="system-badge">Sistema {result.systemUsed}</span>
            </div>

            <div className="result-meta">
              <span className="result-label">
                {result.citations.length > 0
                  ? `Referencias: ${result.citations.join(", ")}`
                  : "Sin citas identificadas"}
              </span>

              {result.abstained && (
                <span className="abstention-badge">
                  Respuesta abstencionista
                </span>
              )}
            </div>

            <div className="result-answer">{result.answer}</div>

            <div className="disclaimer">
              <strong>Advertencia legal</strong>
              <p>{result.disclaimer}</p>
            </div>
          </section>
        )}
      </main>

      {/* SOURCES */}
      <SourcesPanel articles={result?.articles ?? []} />
    </div>
  );
}

export default App;
