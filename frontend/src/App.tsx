import { useEffect, useState } from "react";
import type { FormEvent, KeyboardEvent, ReactNode } from "react";
import { SourcesPanel } from "./components/SourcesPanel";
import { Sidebar, type ChatHistoryItem } from "./components/Sidebar";
import { mockQuery } from "./mock";
import type {
  Language,
  LegalQueryRequest,
  LegalQueryResponse,
  SystemMode,
} from "./types/legal";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";
const HISTORY_KEY = "russian-legal-assistant-history";

type Theme = "dark" | "light";

const SYSTEMS: { id: SystemMode; label: string; hint: string }[] = [
  { id: "A", label: "A", hint: "Modelo base, sin RAG" },
  { id: "B", label: "B", hint: "Modelo base + RAG híbrido" },
  { id: "C", label: "C", hint: "QLoRA, sin contexto" },
  { id: "D", label: "D", hint: "QLoRA + RAG híbrido" },
  { id: "E", label: "E", hint: "D + traducción a ruso" },
];

const EXAMPLES = [
  "¿Qué plazo tiene un extranjero para registrarse tras entrar en Rusia?",
  "¿Qué documentos acreditan la residencia temporal?",
  "¿Cuándo puede ser expulsado un extranjero de Rusia?",
];

/** Convierte los marcadores [n] del texto en botones que activan la fuente n. */
function renderAnswer(
  text: string,
  ids: string[],
  onCite: (id: string) => void,
): ReactNode[] {
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    const id = m ? ids[Number(m[1]) - 1] : undefined;
    return id ? (
      <button key={i} type="button" className="cite" onClick={() => onCite(id)}>
        {m![1]}
      </button>
    ) : (
      <span key={i}>{part}</span>
    );
  });
}

export function App() {
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState("");
  const [language, setLanguage] = useState<Language>("es");
  const [systemMode, setSystemMode] = useState<SystemMode>("D");
  const [referenceDate, setReferenceDate] = useState(
    new Date().toISOString().slice(0, 10),
  );
  const [theme, setTheme] = useState<Theme>("light");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<LegalQueryResponse | null>(null);
  const [activeSource, setActiveSource] = useState<string | null>(null);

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

  async function runQuery() {
    const q = question.trim();
    if (!q || loading) return;

    const payload: LegalQueryRequest = {
      question: q,
      language,
      jurisdiction: "RU",
      systemMode,
      referenceDate,
    };
    setLoading(true);
    setError(null);
    setAsked(q);
    setActiveSource(null);

    try {
      let data: LegalQueryResponse;
      if (USE_MOCK) {
        data = await mockQuery(payload);
      } else {
        const res = await fetch(`${API_URL}/api/query`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok)
          throw new Error(`El servidor respondió con el error ${res.status}.`);
        data = await res.json();
      }
      setResult(data);
      setQuestion("");

      const chat: ChatHistoryItem = {
        id: crypto.randomUUID?.() ?? String(Date.now()),
        title: q.length > 42 ? `${q.slice(0, 42)}...` : q,
        question: q,
        result: data,
        pinned: false,
        updatedAt: new Date().toISOString(),
      };
      setChats((c) => [chat, ...c]);
      setActiveChatId(chat.id);
    } catch (err) {
      setError(
        err instanceof TypeError
          ? `No hay conexión con el backend en ${API_URL}. Arráncalo o usa VITE_USE_MOCK=true.`
          : err instanceof Error
            ? err.message
            : "Error desconocido.",
      );
    } finally {
      setLoading(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void runQuery();
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void runQuery();
    }
  }

  function selectChat(chat: ChatHistoryItem) {
    setAsked(chat.question);
    setResult(chat.result);
    setActiveChatId(chat.id);
    setActiveSource(null);
    setError(null);
  }

  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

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
        onSelectChat={selectChat}
        onTogglePin={(id) =>
          setChats((c) =>
            c.map((x) => (x.id === id ? { ...x, pinned: !x.pinned } : x)),
          )
        }
        onToggleCollapsed={() => setSidebarCollapsed((c) => !c)}
        onToggleTheme={toggleTheme}
      />

      <main className="main-pane">
        <div className="topbar">
          <div
            className="system-switch"
            role="radiogroup"
            aria-label="Sistema de IA"
          >
            <span className="switch-label">Sistema</span>
            {SYSTEMS.map((s) => (
              <button
                key={s.id}
                type="button"
                role="radio"
                aria-checked={systemMode === s.id}
                className={systemMode === s.id ? "on" : ""}
                title={s.hint}
                onClick={() => setSystemMode(s.id)}
              >
                {s.label}
              </button>
            ))}
          </div>
          <p className="system-hint">
            {SYSTEMS.find((s) => s.id === systemMode)?.hint}
          </p>
        </div>

        <div className="thread">
          {!result && !loading && !error && (
            <div className="welcome">
              <h1>Consulta la ley migratoria rusa</h1>
              <p>
                Respondo con base en 115-ФЗ, 109-ФЗ y 114-ФЗ y cito el artículo
                y la redacción vigente en la fecha que elijas.
              </p>
              <div className="examples">
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex}
                    type="button"
                    onClick={() => setQuestion(ex)}
                  >
                    {ex}
                  </button>
                ))}
              </div>
            </div>
          )}

          {(result || loading) && asked && <p className="asked">{asked}</p>}

          {loading && (
            <div className="thinking" role="status">
              <span className="dots" />
              Buscando en la legislación...
            </div>
          )}

          {error && (
            <div className="error-card" role="alert">
              <strong>No se pudo completar la consulta</strong>
              <p>{error}</p>
            </div>
          )}

          {result && !loading && (
            <article className="answer">
              <div className="answer-meta">
                <span className="stamp">Sistema {result.systemUsed}</span>
                {result.abstained && (
                  <span className="stamp stamp-warn">
                    Sin base legal suficiente
                  </span>
                )}
                {result.latencyMs && (
                  <span className="latency">
                    {(result.latencyMs / 1000).toFixed(1)} s
                  </span>
                )}
              </div>
              <div className="answer-body">
                {renderAnswer(
                  result.answer,
                  result.articles.map((a) => a.id),
                  setActiveSource,
                )}
              </div>
              {result.citations.length > 0 && (
                <p className="answer-refs">
                  Citas: {result.citations.join(" · ")}
                </p>
              )}
              <p className="disclaimer">{result.disclaimer}</p>
            </article>
          )}
        </div>

        <form className="composer" onSubmit={onSubmit}>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={onKeyDown}
            rows={2}
            placeholder="Escribe tu pregunta en español, ruso o inglés"
            aria-label="Pregunta jurídica"
          />
          <div className="composer-bar">
            <label>
              Respuesta en
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value as Language)}
              >
                <option value="es">Español</option>
                <option value="ru">Русский</option>
                <option value="en">English</option>
              </select>
            </label>
            <label>
              Ley vigente al
              <input
                type="date"
                value={referenceDate}
                onChange={(e) => setReferenceDate(e.target.value)}
              />
            </label>
            <button
              className="send"
              type="submit"
              disabled={loading || !question.trim()}
            >
              {loading ? "Consultando..." : "Consultar"}
            </button>
          </div>
        </form>
      </main>

      <SourcesPanel
        articles={result?.articles ?? []}
        activeId={activeSource}
        onSelect={setActiveSource}
      />
    </div>
  );
}

export default App;
