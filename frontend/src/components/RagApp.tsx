"use client";

import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  Database,
  FileText,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  Search,
  Send,
  Server,
  Tag,
} from "lucide-react";
import { FormEvent, useEffect, useState } from "react";

import {
  getRagStatus,
  indexRagDocuments,
  loadRagModel,
  queryRag,
} from "../services/api";
import type { RagQueryResponse, RagStatusResponse, RetrievedDoc } from "../types/api";

type RagConnectionState = "idle" | "checking" | "connected" | "failed";
type RagMessage = {
  id: string;
  query: string;
  response: RagQueryResponse;
  createdAt: string;
};
type RagChatSession = {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: RagMessage[];
};

const RAG_STORAGE_KEY = "chamaliya-rag-chats-v1";

function nowIso() {
  return new Date().toISOString();
}

function createId(prefix: string) {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function titleFromQuery(query: string) {
  const normalized = query.trim().replace(/\s+/g, " ");
  if (!normalized) return "New RAG chat";
  return normalized.length > 46 ? `${normalized.slice(0, 46)}…` : normalized;
}

function createRagChat(title = "New RAG chat"): RagChatSession {
  const now = nowIso();
  return {
    id: createId("rag"),
    title,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function loadStoredRagChats(): RagChatSession[] {
  if (typeof window === "undefined") return [createRagChat()];
  try {
    const stored = localStorage.getItem(RAG_STORAGE_KEY);
    if (!stored) return [createRagChat()];
    const parsed = JSON.parse(stored) as RagChatSession[];
    return Array.isArray(parsed) && parsed.length > 0 ? parsed : [createRagChat()];
  } catch {
    return [createRagChat()];
  }
}

function DocCard({ doc, index }: { doc: RetrievedDoc; index: number }) {
  const [expanded, setExpanded] = useState(false);
  const preview = doc.text.length > 160 ? `${doc.text.slice(0, 160)}…` : doc.text;

  return (
    <div className="ragDocCard">
      <div className="ragDocCardHeader" onClick={() => setExpanded((v) => !v)}>
        <span className="ragDocIndex">{index + 1}</span>
        <div className="ragDocMeta">
          {doc.law_reference ? (
            <span className="ragDocRef">
              <FileText size={13} />
              {doc.law_reference}
            </span>
          ) : null}
          {doc.article_number ? (
            <span className="ragDocArticle">{doc.article_number}</span>
          ) : null}
          {doc.thematic_tag ? (
            <span className="ragDocTag">
              <Tag size={12} />
              {doc.thematic_tag}
            </span>
          ) : null}
          {doc.distance !== null ? (
            <span className="ragDocDist">sim {(1 - doc.distance).toFixed(3)}</span>
          ) : null}
        </div>
        <button className="ragDocToggle" type="button" aria-label="Toggle document">
          {expanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
        </button>
      </div>
      {expanded ? (
        <p className="ragDocText">{doc.text}</p>
      ) : (
        <p className="ragDocPreview">{preview}</p>
      )}
    </div>
  );
}

interface RagAppProps {
  backendUrl: string;
  onBackendUrlChange: (url: string) => void;
}

function RagApp({ backendUrl, onBackendUrlChange }: RagAppProps) {
  const [connectionState, setConnectionState] = useState<RagConnectionState>("idle");
  const [ragStatus, setRagStatus] = useState<RagStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [isIndexing, setIsIndexing] = useState(false);
  const [isQuerying, setIsQuerying] = useState(false);

  const [queryDraft, setQueryDraft] = useState("");
  const [docsExpanded, setDocsExpanded] = useState(true);
  const [ragChats, setRagChats] = useState<RagChatSession[]>(loadStoredRagChats);
  const [activeRagChatId, setActiveRagChatId] = useState(() => ragChats[0]?.id ?? "");

  const activeRagChat = ragChats.find((chat) => chat.id === activeRagChatId) ?? ragChats[0];

  useEffect(() => {
    localStorage.setItem(RAG_STORAGE_KEY, JSON.stringify(ragChats));
  }, [ragChats]);

  function updateActiveRagChat(updater: (chat: RagChatSession) => RagChatSession) {
    if (!activeRagChat) return;
    setRagChats((current) => current.map((chat) => (chat.id === activeRagChat.id ? updater(chat) : chat)));
  }

  function createNewRagChat() {
    const chat = createRagChat();
    setRagChats((current) => [chat, ...current]);
    setActiveRagChatId(chat.id);
    setQueryDraft("");
  }

  // ── Status check ───────────────────────────────────────────────────────────
  async function checkBackend(event?: FormEvent) {
    event?.preventDefault();
    setConnectionState("checking");
    setError(null);
    try {
      const status = await getRagStatus(backendUrl);
      setRagStatus(status);
      setConnectionState("connected");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Connection failed");
      setConnectionState("failed");
    }
  }

  // ── Load RAG model ─────────────────────────────────────────────────────────
  async function handleLoadModel() {
    setIsLoadingModel(true);
    setError(null);
    try {
      await loadRagModel(backendUrl);
      const status = await getRagStatus(backendUrl);
      setRagStatus(status);
      setConnectionState("connected");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load RAG model");
    } finally {
      setIsLoadingModel(false);
    }
  }

  // ── Index documents ────────────────────────────────────────────────────────
  async function handleIndex() {
    setIsIndexing(true);
    setError(null);
    try {
      await indexRagDocuments(backendUrl);
      const status = await getRagStatus(backendUrl);
      setRagStatus(status);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Indexing failed");
    } finally {
      setIsIndexing(false);
    }
  }

  // ── Query ──────────────────────────────────────────────────────────────────
  async function handleQuery(event: FormEvent) {
    event.preventDefault();
    const q = queryDraft.trim();
    if (!q || isQuerying) return;

    setIsQuerying(true);
    setError(null);
    try {
      const response = await queryRag(backendUrl, { query: q });
      const message: RagMessage = {
        id: createId("rag-msg"),
        query: q,
        response,
        createdAt: nowIso(),
      };
      updateActiveRagChat((chat) => ({
        ...chat,
        title: chat.messages.length === 0 ? titleFromQuery(q) : chat.title,
        updatedAt: nowIso(),
        messages: [...chat.messages, message],
      }));
      setQueryDraft("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setIsQuerying(false);
    }
  }

  const canQuery =
    Boolean(queryDraft.trim()) &&
    !isQuerying &&
    Boolean(activeRagChat) &&
    Boolean(ragStatus?.retriever_ready) &&
    Boolean(ragStatus?.model_ready);

  const statusLabel = (() => {
    if (connectionState === "checking") return "Checking";
    if (connectionState === "connected") {
      if (!ragStatus?.model_ready) return "Model not loaded";
      if (!ragStatus?.retriever_ready) return "Index empty";
      return "Ready";
    }
    if (connectionState === "failed") return "Failed";
    return "Not checked";
  })();

  const statusClass = (() => {
    if (connectionState === "checking") return "checking";
    if (connectionState === "connected") {
      if (ragStatus?.model_ready && ragStatus?.retriever_ready) return "connected";
      return "needsLoad";
    }
    if (connectionState === "failed") return "failed";
    return "";
  })();

  return (
    <div className="ragWorkspace">
      {/* ── Top bar ── */}
      <header className="topbar">
        <form className="connectionForm" onSubmit={checkBackend}>
          <Server size={18} />
          <input
            aria-label="Backend URL"
            value={backendUrl}
            onChange={(e) => onBackendUrlChange(e.target.value)}
            placeholder="https://xxxx.ngrok-free.app"
          />
          <button type="submit" disabled={connectionState === "checking"}>
            <RefreshCw size={17} />
            Check
          </button>
          <button type="button" onClick={handleLoadModel} disabled={isLoadingModel}>
            <Loader2 className={isLoadingModel ? "spin" : ""} size={17} />
            Load model
          </button>
          <button type="button" onClick={handleIndex} disabled={isIndexing}>
            <Database size={17} className={isIndexing ? "spin" : ""} />
            Index docs
          </button>
        </form>
        <div className={`statusPill ${statusClass}`}>{statusLabel}</div>
      </header>

      {/* ── Error bar ── */}
      {error ? <div className="errorBox">{error}</div> : null}

      {/* ── Status info strip ── */}
      {ragStatus ? (
        <div className="ragStatusStrip">
          <span>
            <BookOpen size={14} />
            {ragStatus.doc_count} docs · {ragStatus.collection_name}
          </span>
          <span>Model: {ragStatus.model_ready ? "✓ loaded" : "✗ not loaded"}</span>
          <span>Index: {ragStatus.retriever_ready ? `✓ ${ragStatus.doc_count} docs` : "✗ empty"}</span>
        </div>
      ) : null}

      {/* ── Query area ── */}
      <div className="ragBody">
        <div className="ragSessionLayout">
          <aside className="ragSessionSidebar">
            <button className="newChatButton" type="button" onClick={createNewRagChat}>
              <MessageSquarePlus size={18} />
              New RAG chat
            </button>
            <div className="ragSessionList">
              {ragChats.map((chat) => (
                <button
                  className={`ragSessionItem ${chat.id === activeRagChat?.id ? "active" : ""}`}
                  key={chat.id}
                  type="button"
                  onClick={() => setActiveRagChatId(chat.id)}
                >
                  <strong>{chat.title}</strong>
                  <span>{chat.messages.length} messages</span>
                </button>
              ))}
            </div>
          </aside>

          <section className="ragSessionMain">
            {/* Query form */}
            <form className="ragQueryBox" onSubmit={handleQuery}>
              <Search size={20} className="ragQueryIcon" />
              <textarea
                className="ragQueryInput"
                value={queryDraft}
                onChange={(e) => setQueryDraft(e.target.value)}
                placeholder="اكتب سؤالك القانوني هنا…"
                rows={3}
                dir="rtl"
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleQuery(e);
                  }
                }}
              />
              <button className="ragQuerySend" type="submit" disabled={!canQuery} aria-label="Send query">
                {isQuerying ? <Loader2 size={20} className="spin" /> : <Send size={20} />}
              </button>
            </form>

            {/* Generating indicator */}
            {isQuerying ? (
              <div className="ragGenerating">
                <Loader2 size={18} className="spin" />
                Retrieving documents and generating answer…
              </div>
            ) : null}

            {/* Results */}
            {activeRagChat?.messages.length ? (
              <div className="ragResults">
                {activeRagChat.messages.map((message) => (
                  <div className="ragTurn" key={message.id}>
                    <p className="ragQuestionText" dir="rtl">{message.query}</p>
                    <div className="ragAnswerBlock">
                      <div className="ragResultHeader">
                        <BookOpen size={18} />
                        <h3>الجواب</h3>
                        <span className="ragResultMeta">
                          {message.response.generation_seconds}s ·{" "}
                          {message.response.completion_tokens ? `${message.response.completion_tokens} tokens` : ""}
                        </span>
                      </div>
                      <p className="ragAnswerText" dir="rtl">
                        {message.response.answer}
                      </p>
                    </div>

                    <div className="ragDocsSection">
                      <button
                        className="ragDocsSectionHeader"
                        type="button"
                        onClick={() => setDocsExpanded((v) => !v)}
                      >
                        {docsExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                        <span>
                          {message.response.retrieved_docs.length} وثيقة مسترجعة
                        </span>
                      </button>
                      {docsExpanded ? (
                        <div className="ragDocList">
                          {message.response.retrieved_docs.map((doc, i) => (
                            <DocCard key={`${message.id}-${doc.id}`} doc={doc} index={i} />
                          ))}
                        </div>
                      ) : null}
                    </div>
                  </div>
                ))}
              </div>
            ) : null}

            {/* Empty state */}
            {!activeRagChat?.messages.length && !isQuerying ? (
              <div className="ragEmptyState">
                <Search size={40} strokeWidth={1.2} />
                <h2>RAG — Moroccan Legal Assistant</h2>
                <p>
                  {!ragStatus
                    ? "Check the backend connection, then load the model and index your documents."
                    : !ragStatus.model_ready
                      ? "Click «Load model» to load the RAFT adapter."
                      : !ragStatus.retriever_ready
                        ? "Click «Index docs» to index your legal documents (RAG_DATA_PATH must be set on the server)."
                        : "Type a legal question in Arabic to retrieve relevant articles and generate an answer."}
                </p>
              </div>
            ) : null}
          </section>
        </div>
      </div>
    </div>
  );
}

export default RagApp;
