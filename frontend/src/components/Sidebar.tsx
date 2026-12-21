import { useState } from "react";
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
          <span className="chat-icon">▤</span>
          <span className="chat-title">{chat.title}</span>
        </button>

        <button
          type="button"
          className={`chat-pin-button ${chat.pinned ? "is-pinned" : ""}`}
          onClick={() => onTogglePin(chat.id)}
          title={chat.pinned ? "Desfijar conversación" : "Fijar conversación"}
          aria-label={
            chat.pinned ? "Desfijar conversación" : "Fijar conversación"
          }
        >
          {chat.pinned ? "📌" : "⌖"}
        </button>
      </div>
    );
  }

  return (
    <aside className={`sidebar ${collapsed ? "is-collapsed" : ""}`}>
      <div className="sidebar-top">
        <div className="sidebar-brand">
          <div className="sidebar-logo">⚖</div>

          {!collapsed && (
            <div className="sidebar-brand-copy">
              <strong>Russian Legal</strong>
              <span>ASSISTANT</span>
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
              ⌕
            </button>
          )}

          <button
            type="button"
            className="sidebar-icon-button"
            onClick={onToggleCollapsed}
            title={
              collapsed ? "Expandir barra lateral" : "Contraer barra lateral"
            }
            aria-label={
              collapsed ? "Expandir barra lateral" : "Contraer barra lateral"
            }
          >
            {collapsed ? "›" : "‹"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <>
          {searchOpen && (
            <div className="sidebar-search">
              <span>⌕</span>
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
                ×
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
                  <span className="section-icon">📌</span>
                  Pins
                </span>
                <span className="section-chevron">{pinsOpen ? "⌄" : "›"}</span>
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
                  <span className="section-icon">◷</span>
                  Recientes
                </span>
                <span className="section-chevron">
                  {recentsOpen ? "⌄" : "›"}
                </span>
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
                  <span>{theme === "dark" ? "☀" : "☾"}</span>
                  {theme === "dark" ? "Modo claro" : "Modo oscuro"}
                </button>
              </div>
            )}

            <button
              type="button"
              className={`sidebar-settings-button ${
                settingsOpen ? "active" : ""
              }`}
              onClick={() => setSettingsOpen((current) => !current)}
            >
              <span>⚙</span>
              <span>Configuración</span>
              <span className="settings-chevron">
                {settingsOpen ? "⌄" : "›"}
              </span>
            </button>

            <div className="sidebar-version">LEGAL INTELLIGENCE · v1.0</div>
          </div>
        </>
      )}

      {collapsed && (
        <div className="sidebar-collapsed-icons">
          <button
            type="button"
            className="sidebar-icon-button"
            title="Pins"
            onClick={onToggleCollapsed}
          >
            📌
          </button>
          <button
            type="button"
            className="sidebar-icon-button"
            title="Recientes"
            onClick={onToggleCollapsed}
          >
            ◷
          </button>
          <button
            type="button"
            className="sidebar-icon-button"
            title="Configuración"
            onClick={onToggleCollapsed}
          >
            ⚙
          </button>
        </div>
      )}
    </aside>
  );
}
