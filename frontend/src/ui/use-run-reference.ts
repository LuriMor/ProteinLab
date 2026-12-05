import { useEffect, useState } from "react";
import { loadResource, resourcePath } from "../api";
import { apiRoutes } from "../api.generated";
import type { RunReferenceView } from "../api.generated";

type ReferenceState =
  | { status: "waiting" | "loading" | "error" }
  | { status: "loaded"; data: RunReferenceView; paused?: boolean };

const pollInterval = 1500;
const maxPolls = 120;

export function useRunReference(runId: string, completed: boolean) {
  const [state, setState] = useState<ReferenceState>({ status: "loading" });
  const [attempt, setAttempt] = useState({ count: 0, retryProvider: false });

  useEffect(() => {
    if (!completed) return;
    const controller = new AbortController();
    const path = resourcePath(apiRoutes.getRunReference.path, "run_id", runId);
    const request = apiRoutes.requestRunReference;
    let timer = 0;
    let remaining = maxPolls;

    async function update(initial: boolean) {
      let result = await loadResource<RunReferenceView>(path, controller);
      if (!current) return;
      if (result.status === "ready" && initial) {
        const retry = attempt.retryProvider && result.data.status === "unavailable" && result.data.retryable;
        const requestPath = resourcePath(request.path, "run_id", runId);
        if (result.data.status === "not_requested" || retry) {
          result = await loadResource<RunReferenceView>(
            requestPath + (retry ? "?retry=true" : ""),
            controller,
            { method: request.method },
          );
          if (!current) return;
        }
      }
      if (result.status !== "ready") {
        setState({ status: "error" });
        return;
      }
      const paused = result.data.status === "pending" && remaining === 0;
      setState({ status: "loaded", data: result.data, paused });
      if (result.data.status === "pending" && !paused) {
        remaining--;
        timer = window.setTimeout(() => void update(false), pollInterval);
      }
    }

    let current = true;
    void update(true);
    return () => {
      current = false;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [runId, completed, attempt]);

  function retry(retryProvider = false) {
    setState({ status: "loading" });
    setAttempt((previous) => ({ count: previous.count + 1, retryProvider }));
  }

  return { state: completed ? state : { status: "waiting" as const }, retry };
}
