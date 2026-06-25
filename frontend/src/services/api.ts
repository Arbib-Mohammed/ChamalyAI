import type {
  ChatRequest,
  ChatResponse,
  CancelChatResponse,
  HealthResponse,
  ModelLoadRequest,
  ModelLoadResponse,
  ModelStatusResponse,
  RagIndexResponse,
  RagLoadResponse,
  RagQueryRequest,
  RagQueryResponse,
  RagStatusResponse,
} from "../types/api";

function normalizeBackendUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url, {
    headers: {
      Accept: "application/json",
      "ngrok-skip-browser-warning": "true",
    },
  });

  if (!response.ok) {
    throw new Error(`Request failed with HTTP ${response.status}: ${response.statusText}`);
  }

  return response.json() as Promise<T>;
}

async function postJson<TResponse, TBody>(url: string, body?: TBody): Promise<TResponse> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "ngrok-skip-browser-warning": "true",
    },
    body: body ? JSON.stringify(body) : undefined,
  });

  if (!response.ok) {
    let detail = `${response.status}: ${response.statusText}`;
    try {
      const errorBody = (await response.json()) as { detail?: string };
      if (errorBody.detail) {
        detail = errorBody.detail;
      }
    } catch {
      // Keep the HTTP status fallback when the response is not JSON.
    }
    throw new Error(detail);
  }

  return response.json() as Promise<TResponse>;
}

export function getBackendHealth(backendUrl: string): Promise<HealthResponse> {
  return getJson<HealthResponse>(`${normalizeBackendUrl(backendUrl)}/api/health`);
}

export function getModelStatus(backendUrl: string): Promise<ModelStatusResponse> {
  return getJson<ModelStatusResponse>(`${normalizeBackendUrl(backendUrl)}/api/model/status`);
}

export function loadModel(backendUrl: string, request?: ModelLoadRequest): Promise<ModelLoadResponse> {
  return postJson<ModelLoadResponse, ModelLoadRequest>(`${normalizeBackendUrl(backendUrl)}/api/model/load`, request);
}

export function sendChatMessage(backendUrl: string, request: ChatRequest): Promise<ChatResponse> {
  return postJson<ChatResponse, ChatRequest>(`${normalizeBackendUrl(backendUrl)}/api/chat`, request);
}

export function cancelChatRequest(backendUrl: string, requestId: string): Promise<CancelChatResponse> {
  return postJson<CancelChatResponse, undefined>(
    `${normalizeBackendUrl(backendUrl)}/api/chat/cancel/${encodeURIComponent(requestId)}`,
  );
}

// ── RAG API ──────────────────────────────────────────────────────────────────

export function getRagStatus(backendUrl: string): Promise<RagStatusResponse> {
  return getJson<RagStatusResponse>(`${normalizeBackendUrl(backendUrl)}/api/rag/status`);
}

export function loadRagModel(backendUrl: string): Promise<RagLoadResponse> {
  return postJson<RagLoadResponse, undefined>(`${normalizeBackendUrl(backendUrl)}/api/rag/load`);
}

export function indexRagDocuments(backendUrl: string): Promise<RagIndexResponse> {
  return postJson<RagIndexResponse, undefined>(`${normalizeBackendUrl(backendUrl)}/api/rag/index`);
}

export function queryRag(backendUrl: string, request: RagQueryRequest): Promise<RagQueryResponse> {
  return postJson<RagQueryResponse, RagQueryRequest>(`${normalizeBackendUrl(backendUrl)}/api/rag/query`, request);
}
