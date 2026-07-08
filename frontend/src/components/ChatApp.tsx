"use client";

import {
  BookOpen,
  CheckCircle2,
  Loader2,
  Menu,
  MessageSquare,
  MessageSquarePlus,
  MoreHorizontal,
  Pencil,
  RefreshCw,
  Send,
  Server,
  Settings,
  Square,
  Trash2,
  X,
} from "lucide-react";

import RagApp, { createRagChat, type RagChatSession } from "./RagApp";
import { FormEvent, useEffect, useMemo, useState } from "react";

import { cancelChatRequest, getBackendHealth, getModelStatus, loadModel, sendChatMessage } from "../services/api";
import type {
  ChatMessagePayload,
  GenerationSettings,
  HealthResponse,
  ModelStatusResponse,
} from "../types/api";

type ConnectionState = "idle" | "checking" | "connected" | "failed";
type MessageRole = "user" | "assistant";
type CheckpointOption = {
  label: string;
  adapterKey: string;
};

type ChatMessage = {
  id: string;
  role: MessageRole;
  content: string;
  createdAt: string;
};

type ChatSession = {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: string;
  updatedAt: string;
};

const STORAGE_KEY = "chamaliya-chat-v2";
const RAG_STORAGE_KEY = "chamaliya-rag-chats-v1";
const CHECKPOINT_OPTIONS: CheckpointOption[] = [
  { label: "Base model", adapterKey: "base" },
  { label: "Final adapter", adapterKey: "final" },
  { label: "Epoch 01", adapterKey: "epoch-01" },
  { label: "Epoch 02", adapterKey: "epoch-02" },
  { label: "Epoch 03", adapterKey: "epoch-03" },
];
const DEFAULT_SYSTEM_PROMPT = `أنت مساعد كيهضر بلهجة شمال المغرب / الشمال المغربي.
جاوب مباشرة على سؤال المستخدم.
ماتخرجش على الموضوع.
ماتكتبش جواب طويل بلا فائدة.
استعمل العربية والدارجة المغربية الشمالية ما أمكن.
تجنب الفرنسية والإنجليزية إلا إذا كان السؤال تقني وضروري.
إلى كان السؤال كيطلب خطوات، عط جواب منظم وواضح.`;

const DEFAULT_GENERATION: GenerationSettings = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  max_new_tokens: 1024,
  min_new_tokens: 1,
  repetition_penalty: 1.18,
  do_sample: true,
};

function createId(prefix: string): string {
  return `${prefix}-${crypto.randomUUID()}`;
}

function nowIso(): string {
  return new Date().toISOString();
}

function createChat(title = "New chat"): ChatSession {
  const now = nowIso();
  return {
    id: createId("chat"),
    title,
    messages: [],
    createdAt: now,
    updatedAt: now,
  };
}

function createMessage(role: MessageRole, content: string): ChatMessage {
  return {
    id: createId("msg"),
    role,
    content,
    createdAt: nowIso(),
  };
}

function titleFromMessage(message: string): string {
  const normalized = message.trim().replace(/\s+/g, " ");
  if (!normalized) return "New chat";
  return normalized.length > 34 ? `${normalized.slice(0, 34)}...` : normalized;
}

function parseNumber(value: string, fallback: number): number {
  const normalized = value.replace(",", ".").trim();
  if (normalized === "") return fallback;
  const parsed = Number(normalized);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function loadStoredChats(): ChatSession[] {
  if (typeof window === "undefined") return [createChat()];

  const stored = localStorage.getItem(STORAGE_KEY);
  if (!stored) return [createChat()];

  try {
    const parsed = JSON.parse(stored) as ChatSession[];
    return Array.isArray(parsed) && parsed.length > 0 ? parsed : [createChat()];
  } catch {
    return [createChat()];
  }
}

function loadStoredRagChats(): RagChatSession[] {
  if (typeof window === "undefined") return [createRagChat()];

  const stored = localStorage.getItem(RAG_STORAGE_KEY);
  if (!stored) return [createRagChat()];

  try {
    const parsed = JSON.parse(stored) as RagChatSession[];
    return Array.isArray(parsed) && parsed.length > 0 ? parsed : [createRagChat()];
  } catch {
    return [createRagChat()];
  }
}

type ActivePage = "chat" | "rag";

function App() {
  const defaultBackendUrl = process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";
  const [backendUrl, setBackendUrl] = useState(defaultBackendUrl);
  const [connectionState, setConnectionState] = useState<ConnectionState>("idle");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [chats, setChats] = useState<ChatSession[]>(loadStoredChats);
  const [activeChatId, setActiveChatId] = useState(() => chats[0]?.id ?? "");
  const [ragChats, setRagChats] = useState<RagChatSession[]>(loadStoredRagChats);
  const [activeRagChatId, setActiveRagChatId] = useState(() => ragChats[0]?.id ?? "");
  const [messageDraft, setMessageDraft] = useState("");
  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_SYSTEM_PROMPT);
  const [evaluationMode, setEvaluationMode] = useState(true);
  const [generation, setGeneration] = useState<GenerationSettings>(DEFAULT_GENERATION);
  const [isSending, setIsSending] = useState(false);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [selectedAdapterKey, setSelectedAdapterKey] = useState(CHECKPOINT_OPTIONS[1].adapterKey);
  const [openMenuId, setOpenMenuId] = useState<string | null>(null);
  const [renamingChatId, setRenamingChatId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [activePage, setActivePage] = useState<ActivePage>("chat");

  const activeChat = chats.find((chat) => chat.id === activeChatId) ?? chats[0];
  const activeRagChat = ragChats.find((chat) => chat.id === activeRagChatId) ?? ragChats[0];
  const selectedAdapter = CHECKPOINT_OPTIONS.find((option) => option.adapterKey === selectedAdapterKey) ?? CHECKPOINT_OPTIONS[1];
  const loadedAdapterKey = modelStatus?.active_adapter_key ?? null;
  const isSelectedAdapterLoaded = Boolean(modelStatus?.loaded && loadedAdapterKey === selectedAdapter.adapterKey);
  const canSendMessage = Boolean(messageDraft.trim() && !isSending && isSelectedAdapterLoaded);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  }, [chats]);

  useEffect(() => {
    localStorage.setItem(RAG_STORAGE_KEY, JSON.stringify(ragChats));
  }, [ragChats]);

  const statusLabel = useMemo(() => {
    if (connectionState === "checking") return "Checking";
    if (connectionState === "connected" && modelStatus?.loaded && loadedAdapterKey !== selectedAdapter.adapterKey) {
      return "Load required";
    }
    if (connectionState === "connected") return modelStatus?.loaded ? "Model ready" : "Connected";
    if (connectionState === "failed") return "Failed";
    return "Not checked";
  }, [connectionState, loadedAdapterKey, modelStatus?.loaded, selectedAdapter.adapterKey]);

  function updateActiveChat(updater: (chat: ChatSession) => ChatSession) {
    setChats((current) => current.map((chat) => (chat.id === activeChat.id ? updater(chat) : chat)));
  }

  function createNewChat() {
    const chat = createChat();
    setChats((current) => [chat, ...current]);
    setActiveChatId(chat.id);
    setOpenMenuId(null);
  }

  function updateActiveRagChat(updater: (chat: RagChatSession) => RagChatSession) {
    if (!activeRagChat) return;
    setRagChats((current) => current.map((chat) => (chat.id === activeRagChat.id ? updater(chat) : chat)));
  }

  function createNewRagChat() {
    const chat = createRagChat();
    setRagChats((current) => [chat, ...current]);
    setActiveRagChatId(chat.id);
    setOpenMenuId(null);
  }

  function deleteChat(chatId: string) {
    setChats((current) => {
      const remaining = current.filter((chat) => chat.id !== chatId);
      if (remaining.length === 0) {
        const replacement = createChat();
        setActiveChatId(replacement.id);
        return [replacement];
      }

      if (activeChatId === chatId) {
        setActiveChatId(remaining[0].id);
      }
      return remaining;
    });
    setOpenMenuId(null);
  }

  function deleteRagChat(chatId: string) {
    setRagChats((current) => {
      const remaining = current.filter((chat) => chat.id !== chatId);
      if (remaining.length === 0) {
        const replacement = createRagChat();
        setActiveRagChatId(replacement.id);
        return [replacement];
      }

      if (activeRagChatId === chatId) {
        setActiveRagChatId(remaining[0].id);
      }
      return remaining;
    });
    setOpenMenuId(null);
  }

  function startRename(chat: ChatSession) {
    setRenamingChatId(chat.id);
    setRenameDraft(chat.title);
    setOpenMenuId(null);
  }

  function submitRename(event: FormEvent) {
    event.preventDefault();
    const nextTitle = renameDraft.trim() || "Untitled chat";
    setChats((current) =>
      current.map((chat) =>
        chat.id === renamingChatId ? { ...chat, title: nextTitle, updatedAt: nowIso() } : chat,
      ),
    );
    setRenamingChatId(null);
    setRenameDraft("");
  }

  async function checkBackend(event?: FormEvent) {
    event?.preventDefault();
    setConnectionState("checking");
    setError(null);

    try {
      const [healthResponse, modelResponse] = await Promise.all([
        getBackendHealth(backendUrl),
        getModelStatus(backendUrl),
      ]);
      setHealth(healthResponse);
      setModelStatus(modelResponse);
      setConnectionState("connected");
    } catch (unknownError) {
      const message = unknownError instanceof Error ? unknownError.message : "Unknown connection error";
      setError(message);
      setConnectionState("failed");
    }
  }

  async function handleLoadModel() {
    setIsLoadingModel(true);
    setError(null);
    try {
      await loadModel(backendUrl, { adapter_key: selectedAdapter.adapterKey });
      const status = await getModelStatus(backendUrl);
      setModelStatus(status);
      setConnectionState("connected");
    } catch (unknownError) {
      const message = unknownError instanceof Error ? unknownError.message : "Unable to load model";
      setError(message);
    } finally {
      setIsLoadingModel(false);
    }
  }

  async function submitMessage(event: FormEvent) {
    event.preventDefault();
    const content = messageDraft.trim();
    if (!content || isSending || !activeChat || !isSelectedAdapterLoaded) return;

    const userMessage = createMessage("user", content);
    const previousMessages = activeChat.messages;
    const nextTitle = previousMessages.length === 0 ? titleFromMessage(content) : activeChat.title;

    updateActiveChat((chat) => ({
      ...chat,
      title: nextTitle,
      messages: [...chat.messages, userMessage],
      updatedAt: nowIso(),
    }));
    setMessageDraft("");
    setIsSending(true);
    const requestId = createId("req");
    setActiveRequestId(requestId);
    setError(null);

    const history: ChatMessagePayload[] = evaluationMode ? [] : previousMessages.map((message) => ({
      role: message.role,
      content: message.content,
    }));

    try {
      const response = await sendChatMessage(backendUrl, {
        request_id: requestId,
        message: content,
        history,
        system_prompt: evaluationMode ? null : systemPrompt.trim() || null,
        generation,
      });

      const prefix = response.cancelled ? "Stopped.\n\n" : "";
      const assistantMessage = createMessage("assistant", `${prefix}${response.answer || "(empty response)"}`);
      updateActiveChat((chat) => ({
        ...chat,
        messages: [...chat.messages, assistantMessage],
        updatedAt: nowIso(),
      }));
    } catch (unknownError) {
      const message = unknownError instanceof Error ? unknownError.message : "Chat request failed";
      setError(message);
      updateActiveChat((chat) => ({
        ...chat,
        messages: [...chat.messages, createMessage("assistant", `Error: ${message}`)],
        updatedAt: nowIso(),
      }));
    } finally {
      setIsSending(false);
      setActiveRequestId(null);
    }
  }

  async function stopGeneration() {
    if (!activeRequestId) return;

    try {
      await cancelChatRequest(backendUrl, activeRequestId);
    } catch (unknownError) {
      const message = unknownError instanceof Error ? unknownError.message : "Unable to stop generation";
      setError(message);
    }
  }

  function updateGeneration<K extends keyof GenerationSettings>(key: K, value: GenerationSettings[K]) {
    setGeneration((current) => ({ ...current, [key]: value }));
  }

  return (
    <main className="shell">
      <aside className="sidebar">
        {/* ── Brand ── */}
        <div className="brand">
          <span className="brandMark">C</span>
          <div>
            <strong>Chamaliya</strong>
            <span>AI workspace</span>
          </div>
        </div>

        {/* ── Page navigation ── */}
        <nav className="sidebarNav">
          <button
            id="nav-chat"
            className={`navTab ${activePage === "chat" ? "active" : ""}`}
            type="button"
            onClick={() => setActivePage("chat")}
          >
            <MessageSquare size={18} />
            Chat
          </button>
          <button
            id="nav-rag"
            className={`navTab ${activePage === "rag" ? "active" : ""}`}
            type="button"
            onClick={() => setActivePage("rag")}
          >
            <BookOpen size={18} />
            RAG
          </button>
        </nav>

        {/* ── Chat history (only on Chat page) ── */}
        {activePage === "chat" ? (
          <div className="sidebarHistory">
            <button className="newChatButton" type="button" onClick={createNewChat}>
              <MessageSquarePlus size={18} />
              New chat
            </button>

            <div className="chatList">
              {chats.map((chat) => (
                <div className={`chatListItem ${chat.id === activeChat.id ? "active" : ""}`} key={chat.id}>
                  {renamingChatId === chat.id ? (
                    <form className="renameForm" onSubmit={submitRename}>
                      <input
                        autoFocus
                        value={renameDraft}
                        onChange={(event) => setRenameDraft(event.target.value)}
                        onBlur={submitRename}
                      />
                    </form>
                  ) : (
                    <button className="chatTitleButton" type="button" onClick={() => setActiveChatId(chat.id)}>
                      {chat.title}
                    </button>
                  )}
                  <button
                    className="iconButton"
                    type="button"
                    aria-label="Chat actions"
                    onClick={() => setOpenMenuId(openMenuId === chat.id ? null : chat.id)}
                  >
                    <MoreHorizontal size={18} />
                  </button>
                  {openMenuId === chat.id ? (
                    <div className="chatMenu">
                      <button type="button" onClick={() => startRename(chat)}>
                        <Pencil size={16} />
                        Rename
                      </button>
                      <button type="button" onClick={() => deleteChat(chat.id)}>
                        <Trash2 size={16} />
                        Delete
                      </button>
                    </div>
                  ) : null}
                </div>
              ))}
            </div>
          </div>
        ) : null}

        {activePage === "rag" ? (
          <div className="sidebarHistory">
            <button className="newChatButton" type="button" onClick={createNewRagChat}>
              <MessageSquarePlus size={18} />
              New RAG chat
            </button>

            <div className="chatList">
              {ragChats.map((chat) => (
                <div className={`chatListItem ragChatListItem ${chat.id === activeRagChat?.id ? "active" : ""}`} key={chat.id}>
                  <button className="chatTitleButton ragTitleButton" type="button" onClick={() => setActiveRagChatId(chat.id)}>
                    <span>{chat.title}</span>
                    <small>{chat.messages.length} messages</small>
                  </button>

                  <button
                    className="iconButton"
                    type="button"
                    aria-label="RAG chat actions"
                    onClick={() => setOpenMenuId(openMenuId === chat.id ? null : chat.id)}
                  >
                    <MoreHorizontal size={18} />
                  </button>

                  {openMenuId === chat.id ? (
                    <div className="chatMenu">
                      <button type="button" onClick={() => deleteRagChat(chat.id)}>
                        <Trash2 size={16} />
                        Delete
                      </button>
                    </div>
                  ) : null}
                </div>
              ))}
            </div>
          </div>
        ) : null}
      </aside>

      {activePage === "rag" ? (
        <RagApp
          backendUrl={backendUrl}
          onBackendUrlChange={setBackendUrl}
          activeRagChat={activeRagChat}
          onUpdateActiveRagChat={updateActiveRagChat}
        />
      ) : (
      <section className="workspace">
        <header className="topbar">
          <form className="connectionForm" onSubmit={checkBackend}>
            <Server size={18} />
            <input
              aria-label="Backend URL"
              value={backendUrl}
              onChange={(event) => setBackendUrl(event.target.value)}
              placeholder="https://xxxx.ngrok-free.app"
            />
            <button type="submit" disabled={connectionState === "checking"}>
              <RefreshCw size={17} />
              Check
            </button>
            <button type="button" onClick={handleLoadModel} disabled={isLoadingModel}>
              <Loader2 className={isLoadingModel ? "spin" : ""} size={17} />
              Load
            </button>
          </form>
          <button className="settingsToggle" type="button" onClick={() => setSettingsOpen((value) => !value)}>
            {settingsOpen ? <X size={18} /> : <Menu size={18} />}
            Settings
          </button>
          <div className={`statusPill ${connectionState} ${modelStatus?.loaded && !isSelectedAdapterLoaded ? "needsLoad" : ""}`}>
            {modelStatus?.loaded ? <CheckCircle2 size={16} /> : null}
            {statusLabel}
          </div>
        </header>

        {error ? <div className="errorBox">{error}</div> : null}

        <div className={`chatLayout ${settingsOpen ? "withSettings" : ""}`}>
          <section className="conversation">
            <div className="messageScroller">
              {activeChat.messages.length === 0 ? (
                <div className="emptyState">
                  <h1>Chamaliya Chat</h1>
                  <p>Start a conversation with the Kaggle/ngrok backend once the model is loaded.</p>
                </div>
              ) : (
                activeChat.messages.map((message) => (
                  <article className={`messageRow ${message.role}`} key={message.id}>
                    <div className="messageBubble">
                      <span>{message.role === "user" ? "You" : "Chamaliya"}</span>
                      <p>{message.content}</p>
                    </div>
                  </article>
                ))
              )}
              {isSending ? (
                <article className="messageRow assistant">
                  <div className="messageBubble">
                    <span>Chamaliya</span>
                    <p className="typing">
                      <Loader2 className="spin" size={16} />
                      Generating...
                    </p>
                  </div>
                </article>
              ) : null}
            </div>

            <form className="composer" onSubmit={submitMessage}>
              <textarea
                value={messageDraft}
                onChange={(event) => setMessageDraft(event.target.value)}
                placeholder="Message Chamaliya..."
                rows={2}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void submitMessage(event);
                  }
                }}
              />
              <button
                className={isSending ? "stopButton" : ""}
                type={isSending ? "button" : "submit"}
                disabled={!isSending && !canSendMessage}
                onClick={isSending ? stopGeneration : undefined}
                aria-label={isSending ? "Stop generation" : "Send message"}
              >
                {isSending ? <Square size={17} fill="currentColor" /> : <Send size={18} />}
              </button>
            </form>
          </section>

          {settingsOpen ? (
            <aside className="settingsPanel">
              <div className="panelHeader">
                <Settings size={20} />
                <h2>Generation</h2>
              </div>

              <label>
                Model target
                <select value={selectedAdapterKey} onChange={(event) => setSelectedAdapterKey(event.target.value)}>
                  {CHECKPOINT_OPTIONS.map((option) => (
                    <option key={option.adapterKey} value={option.adapterKey}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="checkboxLabel">
                <input
                  type="checkbox"
                  checked={evaluationMode}
                  onChange={(event) => setEvaluationMode(event.target.checked)}
                />
                Evaluation mode
              </label>

              <label>
                System prompt
                <textarea
                  className="systemPrompt"
                  value={systemPrompt}
                  onChange={(event) => setSystemPrompt(event.target.value)}
                  disabled={evaluationMode}
                  rows={7}
                />
              </label>

              <label>
                Temperature
                <input
                  type="number"
                  min="0"
                  max="2"
                  step="0.1"
                  value={generation.temperature}
                  onChange={(event) =>
                    updateGeneration("temperature", parseNumber(event.target.value, generation.temperature))
                  }
                />
              </label>

              <label>
                Top p
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.05"
                  value={generation.top_p}
                  onChange={(event) => updateGeneration("top_p", parseNumber(event.target.value, generation.top_p))}
                />
              </label>

              <label>
                Top k
                <input
                  type="number"
                  min="0"
                  step="1"
                  value={generation.top_k}
                  onChange={(event) => updateGeneration("top_k", Math.trunc(parseNumber(event.target.value, generation.top_k)))}
                />
              </label>

              <label>
                Max tokens
                <input
                  type="number"
                  min="1"
                  step="1"
                  value={generation.max_new_tokens}
                  onChange={(event) =>
                    updateGeneration(
                      "max_new_tokens",
                      Math.max(1, Math.trunc(parseNumber(event.target.value, generation.max_new_tokens))),
                    )
                  }
                />
              </label>

              <label>
                Min tokens
                <input
                  type="number"
                  min="0"
                  step="1"
                  value={generation.min_new_tokens}
                  onChange={(event) =>
                    updateGeneration(
                      "min_new_tokens",
                      Math.max(0, Math.trunc(parseNumber(event.target.value, generation.min_new_tokens))),
                    )
                  }
                />
              </label>

              <label>
                Repetition penalty
                <input
                  type="number"
                  min="0.1"
                  step="0.05"
                  value={generation.repetition_penalty}
                  onChange={(event) =>
                    updateGeneration(
                      "repetition_penalty",
                      parseNumber(event.target.value, generation.repetition_penalty),
                    )
                  }
                />
              </label>

              <label className="checkboxLabel">
                <input
                  type="checkbox"
                  checked={generation.do_sample}
                  onChange={(event) => updateGeneration("do_sample", event.target.checked)}
                />
                Sampling
              </label>

              <div className="statusBox">
                <strong>{health?.app_name ?? "Backend not checked"}</strong>
                <span>{modelStatus?.message ?? "Run Check after setting the backend URL."}</span>
                <span>Selected: {selectedAdapter.label}</span>
                <span>Active: {modelStatus?.active_adapter_label ?? "None"}</span>
                {modelStatus?.base_model_id ? <span>Base: {modelStatus.base_model_id}</span> : null}
                {modelStatus?.loaded && !isSelectedAdapterLoaded ? (
                  <span className="loadRequired">Selection changed. Click Load to activate.</span>
                ) : null}
                <span>
                  Mode:{" "}
                  {evaluationMode
                    ? "Evaluation, only the current prompt is sent."
                    : "Chat, history and system prompt are sent."}
                </span>
                <span>Generation settings apply on the next message.</span>
              </div>
            </aside>
          ) : null}
        </div>
      </section>
      )}
    </main>
  );
}

export default App;
