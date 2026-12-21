import { useState } from "react";
import type { ReactNode } from "react";
import type { LegalQueryResponse } from "../types/legal";
import "./Sidebar.css";

export interface ChatHistoryItem {
  id: string;
  title: string;
  question: string;
  result: LegalQueryResponse;
  pinned: boolean;
  updatedAt: string;
}

/* Iconos de línea (estilo Lucide), sin dependencias. Heredan color con currentColor. */
const PATHS: Record<string, ReactNode> = {
  scale: (
    <>
      <path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z" />
      <path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z" />
      <path d="M7 21h10" />
      <path d="M12 3v18" />
      <path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2" />
    </>
  ),
  search: (
    <>
      <circle cx="11" cy="11" r="8" />
      <path d="m21 21-4.3-4.3" />
    </>
  ),
  panel: (
    <>
      <rect x="3" y="3" width="18" height="18" rx="2" />
      <path d="M9 3v18" />
    </>
  ),
  pin: (
    <>
      <path d="M12 17v5" />
      <path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="10" />
      <path d="M12 6v6l4 2" />
    </>
  ),
  settings: (
    <>
      <path d="M21 4h-7M10 4H3M21 12h-9M8 12H3M21 20h-5M12 20H3M14 2v4M8 10v4M16 18v4" />
    </>
  ),
  sun: (
    <>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2m-7.07-17.07 1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
    </>
  ),
  moon: <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />,
  down: <path d="m6 9 6 6 6-6" />,
  right: <path d="m9 18 6-6-6-6" />,
  close: <path d="M18 6 6 18M6 6l12 12" />,
};

function Icon({
  name,
  size = 20,
}: {
  name: keyof typeof PATHS;
  size?: number;
}) {
  return (
    <svg
      className="ico"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  );
}

interface SidebarProps {
  chats: ChatHistoryItem[];
  activeChatId: string | null;
  collapsed: boolean;
  theme: "dark" | "light";
  onSelectChat: (chat: ChatHistoryItem) => void;
  onTogglePin: (id: string) => void;
  onToggleCollapsed: () => void;
  onToggleTheme: () => void;
}

export function Sidebar({
  chats,
  activeChatId,
  collapsed,
  theme,
  onSelectChat,
  onTogglePin,
  onToggleCollapsed,
  onToggleTheme,
}: SidebarProps) {
  const [searchOpen, setSearchOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [pinsOpen, setPinsOpen] = useState(true);
  const [recentsOpen, setRecentsOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const normalizedSearch = search.toLowerCase().trim();
  const filteredChats = chats.filter((chat) =>
    chat.title.toLowerCase().includes(normalizedSearch),
  );
  const pinnedChats = filteredChats.filter((chat) => chat.pinned);
  const recentChats = filteredChats.filter((chat) => !chat.pinned);

  function renderChat(chat: ChatHistoryItem) {
    const label = chat.pinned ? "Desfijar conversación" : "Fijar conversación";
    return (
      <div
        key={chat.id}
        className={`sidebar-chat ${activeChatId === chat.id ? "active" : ""}`}
      >
        <button
          type="button"
          className="sidebar-chat-select"
          onClick={() => onSelectChat(chat)}
          title={chat.title}
        >
          <span className="chat-title">{chat.title}</span>
        </button>
        <button
          type="button"
          className={`chat-pin-button ${chat.pinned ? "is-pinned" : ""}`}
          onClick={() => onTogglePin(chat.id)}
          title={label}
          aria-label={label}
        >
          <Icon name="pin" size={16} />
        </button>
      </div>
    );
  }

  const toggleLabel = collapsed
    ? "Expandir barra lateral"
    : "Contraer barra lateral";

  return (
    <aside className={`sidebar ${collapsed ? "is-collapsed" : ""}`}>
      <div className="sidebar-top">
        <div className="sidebar-brand">
          <div className="sidebar-logo">
            <Icon name="scale" size={22} />
          </div>
          {!collapsed && (
            <div className="sidebar-brand-copy">
              <strong>Russian Legal</strong>
              <span>Assistant</span>
            </div>
          )}
        </div>

        <div className="sidebar-header-actions">
          {!collapsed && (
            <button
              type="button"
              className="sidebar-icon-button"
              onClick={() => {
                setSearchOpen((current) => !current);
                setSearch("");
              }}
              title="Buscar en el historial"
              aria-label="Buscar en el historial"
            >
              <Icon name="search" />
            </button>
          )}
          <button
            type="button"
            className="sidebar-icon-button"
            onClick={onToggleCollapsed}
            title={toggleLabel}
            aria-label={toggleLabel}
          >
            <Icon name="panel" />
          </button>
        </div>
      </div>

      {!collapsed && (
        <>
          {searchOpen && (
            <div className="sidebar-search">
              <Icon name="search" size={18} />
              <input
                autoFocus
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Buscar conversaciones..."
                aria-label="Buscar conversaciones"
              />
              <button
                type="button"
                onClick={() => {
                  setSearch("");
                  setSearchOpen(false);
                }}
                aria-label="Cerrar búsqueda"
              >
                <Icon name="close" size={18} />
              </button>
            </div>
          )}

          <div className="sidebar-sections">
            <section className="sidebar-section">
              <button
                type="button"
                className="sidebar-section-heading"
                onClick={() => setPinsOpen((current) => !current)}
              >
                <span className="section-name">
                  <Icon name="pin" />
                  Fijadas
                </span>
                <Icon name={pinsOpen ? "down" : "right"} size={16} />
              </button>
              {pinsOpen && (
                <div className="sidebar-chat-list">
                  {pinnedChats.length > 0 ? (
                    pinnedChats.map(renderChat)
                  ) : (
                    <p className="sidebar-empty">
                      Tus conversaciones fijadas aparecerán aquí.
                    </p>
                  )}
                </div>
              )}
            </section>

            <section className="sidebar-section">
              <button
                type="button"
                className="sidebar-section-heading"
                onClick={() => setRecentsOpen((current) => !current)}
              >
                <span className="section-name">
                  <Icon name="clock" />
                  Recientes
                </span>
                <Icon name={recentsOpen ? "down" : "right"} size={16} />
              </button>
              {recentsOpen && (
                <div className="sidebar-chat-list">
                  {recentChats.length > 0 ? (
                    recentChats.map(renderChat)
                  ) : (
                    <p className="sidebar-empty">
                      No hay conversaciones recientes.
                    </p>
                  )}
                </div>
              )}
            </section>
          </div>

          <div className="sidebar-bottom">
            {settingsOpen && (
              <div className="sidebar-settings-panel">
                <span>Apariencia</span>
                <button
                  type="button"
                  className="sidebar-theme-button"
                  onClick={onToggleTheme}
                >
                  <Icon name={theme === "dark" ? "sun" : "moon"} />
                  {theme === "dark" ? "Modo claro" : "Modo oscuro"}
                </button>
              </div>
            )}
            <button
              type="button"
              className={`sidebar-settings-button ${settingsOpen ? "active" : ""}`}
              onClick={() => setSettingsOpen((current) => !current)}
            >
              <Icon name="settings" />
              <span>Configuración</span>
              <span className="settings-chevron">
                <Icon name={settingsOpen ? "down" : "right"} size={16} />
              </span>
            </button>
            <div className="sidebar-version">Legal Intelligence v1.0</div>
          </div>
        </>
      )}

      {collapsed && (
        <div className="sidebar-collapsed-icons">
          <button
            type="button"
            className="sidebar-icon-button"
            title="Fijadas"
            aria-label="Fijadas"
            onClick={onToggleCollapsed}
          >
            <Icon name="pin" />
          </button>
          <button
            type="button"
            className="sidebar-icon-button"
            title="Recientes"
            aria-label="Recientes"
            onClick={onToggleCollapsed}
          >
            <Icon name="clock" />
          </button>
          <button
            type="button"
            className="sidebar-icon-button"
            title="Configuración"
            aria-label="Configuración"
            onClick={onToggleCollapsed}
          >
            <Icon name="settings" />
          </button>
        </div>
      )}
    </aside>
  );
}
