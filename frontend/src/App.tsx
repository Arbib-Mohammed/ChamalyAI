import { RefreshCw, Server, Settings } from "lucide-react";
import { FormEvent, useMemo, useState } from "react";

import { getBackendHealth, getModelStatus } from "./services/api";
import type { HealthResponse, ModelStatusResponse } from "./types/api";

type ConnectionState = "idle" | "checking" | "connected" | "failed";

function App() {
  const defaultBackendUrl = import.meta.env.VITE_BACKEND_URL ?? "http://localhost:8000";
  const [backendUrl, setBackendUrl] = useState(defaultBackendUrl);
  const [connectionState, setConnectionState] = useState<ConnectionState>("idle");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const statusLabel = useMemo(() => {
    if (connectionState === "checking") return "Checking";
    if (connectionState === "connected") return "Connected";
    if (connectionState === "failed") return "Failed";
    return "Not checked";
  }, [connectionState]);

  async function checkBackend(event?: FormEvent) {
    event?.preventDefault();
    setConnectionState("checking");
    setError(null);
    setHealth(null);
    setModelStatus(null);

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

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brandMark">C</span>
          <div>
            <strong>Chamaliya</strong>
            <span>V0 connectivity</span>
          </div>
        </div>

        <button className="newChatButton" type="button" disabled>
          New chat in V2
        </button>

        <div className="sidebarNote">
          V0 verifies backend/frontend wiring only. Chat, history, rename and delete actions start in V2.
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <h1>Backend Connection</h1>
            <p>Use this screen to verify local, Kaggle/ngrok, or cloud backend access.</p>
          </div>
          <div className={`statusPill ${connectionState}`}>{statusLabel}</div>
        </header>

        <section className="panel">
          <div className="panelHeader">
            <Server size={20} />
            <h2>API URL</h2>
          </div>

          <form className="connectionForm" onSubmit={checkBackend}>
            <input
              aria-label="Backend URL"
              value={backendUrl}
              onChange={(event) => setBackendUrl(event.target.value)}
              placeholder="http://localhost:8000"
            />
            <button type="submit" disabled={connectionState === "checking"}>
              <RefreshCw size={18} />
              Check
            </button>
          </form>

          {error ? <div className="errorBox">{error}</div> : null}
        </section>

        <section className="grid">
          <article className="panel">
            <div className="panelHeader">
              <Settings size={20} />
              <h2>Health</h2>
            </div>
            <pre>{health ? JSON.stringify(health, null, 2) : "No health response yet."}</pre>
          </article>

          <article className="panel">
            <div className="panelHeader">
              <Server size={20} />
              <h2>Model Status</h2>
            </div>
            <pre>{modelStatus ? JSON.stringify(modelStatus, null, 2) : "No model status yet."}</pre>
          </article>
        </section>
      </section>
    </main>
  );
}

export default App;
