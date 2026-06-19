import type { HealthResponse, ModelStatusResponse } from "../types/api";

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

export function getBackendHealth(backendUrl: string): Promise<HealthResponse> {
  return getJson<HealthResponse>(`${normalizeBackendUrl(backendUrl)}/api/health`);
}

export function getModelStatus(backendUrl: string): Promise<ModelStatusResponse> {
  return getJson<ModelStatusResponse>(`${normalizeBackendUrl(backendUrl)}/api/model/status`);
}
