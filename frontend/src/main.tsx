import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

type ProbeStatus = "checking" | "reachable" | "ready" | "unavailable";

const labels: Record<ProbeStatus, string> = {
  checking: "Checking…",
  reachable: "Reachable",
  ready: "Ready",
  unavailable: "Unavailable",
};

async function checkStatus(
  path: string,
  expected: string,
  success: ProbeStatus,
  signal: AbortSignal,
): Promise<ProbeStatus> {
  try {
    const response = await fetch(path, { signal, cache: "no-store" });
    if (response.ok) {
      const body: unknown = await response.json();
      if (body && typeof body === "object" && "status" in body && body.status === expected) {
        return success;
      }
    }
  } catch {
    return "unavailable";
  }
  return "unavailable";
}

function App() {
  const [health, setHealth] = useState<ProbeStatus>("checking");
  const [readiness, setReadiness] = useState<ProbeStatus>("checking");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let active = true;
    const timeout = window.setTimeout(() => controller.abort(), 5000);

    const healthCheck = checkStatus("/api/health", "ok", "reachable", signal).then((status) => {
      if (active) setHealth(status);
    });
    const readinessCheck = checkStatus("/api/ready", "ready", "ready", signal).then((status) => {
      if (active) setReadiness(status);
    });
    void Promise.all([healthCheck, readinessCheck]).then(() => window.clearTimeout(timeout));

    return () => {
      active = false;
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [attempt]);

  function checkAgain() {
    setHealth("checking");
    setReadiness("checking");
    setAttempt((previous) => previous + 1);
  }

  return (
    <main className="setup">
      <h1>ProteinLab</h1>
      <section className="status-panel" aria-labelledby="status-title">
        <div className="status-heading">
          <h2 id="status-title">Service status</h2>
          <button type="button" onClick={checkAgain}>Check again</button>
        </div>
        <div role="status">
          <dl>
            <div>
              <dt>Backend</dt>
              <dd>{labels[health]}</dd>
            </div>
            <div>
              <dt>Database</dt>
              <dd>{labels[readiness]}</dd>
            </div>
          </dl>
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("app")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
