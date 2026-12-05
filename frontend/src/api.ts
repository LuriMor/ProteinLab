import { useEffect, useState } from "react";
import { apiRoutes } from "./api.generated";
import type { PreviewRequest, PreviewView } from "./api.generated";

type Resource<T> =
  | { status: "loading" }
  | { status: "ready"; data: T }
  | { status: "error"; notFound: boolean; invalid?: string; responseStatus?: number };

export async function loadResource<T>(path: string, controller: AbortController, request?: RequestInit): Promise<Resource<T>> {
  const timeout = window.setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch(path, { ...request, signal: controller.signal, cache: "no-store" });
    if ((response.status === 422 || response.status === 413) && request?.method === "POST") {
      const problem = await response.json() as { message?: string };
      return { status: "error", notFound: false, invalid: problem?.message || "Invalid sequence." };
    }
    if (!response.ok) return { status: "error", notFound: response.status === 404, responseStatus: response.status };

    const envelope = await response.json() as { success: boolean; data: T | null };
    return envelope?.success === true && envelope.data != null
      ? { status: "ready", data: envelope.data }
      : { status: "error", notFound: false };
  } catch {
    return { status: "error", notFound: false };
  } finally {
    window.clearTimeout(timeout);
  }
}

export function resourcePath(template: string, parameter: string, value: string) {
  return template.replace("{" + parameter + "}", encodeURIComponent(value));
}

export function useResource<T>(path: string | null, revision?: unknown) {
  const [result, setResult] = useState<{ path: string; resource: Resource<T> }>();
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    let current = true;
    void loadResource<T>(path, controller).then((resource) => {
      if (current) setResult({ path, resource });
    });

    return () => {
      current = false;
      controller.abort();
    };
  }, [path, revision, attempt]);

  function retry() {
    setResult(undefined);
    setAttempt((previous) => previous + 1);
  }

  const resource: Resource<T> = result?.path === path ? result.resource : { status: "loading" };
  return { resource, retry };
}

export function useInitialPreview(draft: string) {
  const sequence = draft.trim();
  const [result, setResult] = useState<{ sequence: string; attempt: number; resource: Resource<PreviewView> }>();
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!sequence) return;
    const controller = new AbortController();
    let current = true;
    const timer = window.setTimeout(() => {
      const request: PreviewRequest = { sequence, representation: "heavy_atom" };
      const { method, path } = apiRoutes.createPreview;
      void loadResource<PreviewView>(path, controller, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      }).then((resource) => {
        if (current) setResult({ sequence, attempt, resource });
      });
    }, 250);

    return () => {
      current = false;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [sequence, attempt]);

  const resource: Resource<PreviewView> | { status: "empty" } = !sequence ? { status: "empty" }
    : result?.sequence === sequence && result.attempt === attempt ? result.resource : { status: "loading" };
  return { resource, retry: () => setAttempt((previous) => previous + 1) };
}

export async function sendJson<T>(path: string, method: string, body: object, keepalive = false) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch(path, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
      keepalive,
      signal: controller.signal,
    });
    if (!response.ok) return { ok: false as const, status: response.status };
    const envelope = await response.json() as { success: boolean; data: T | null };
    if (envelope?.success && envelope.data != null) return { ok: true as const, data: envelope.data };
    return { ok: false as const, status: response.status };
  } catch {
    return { ok: false as const, status: 0 };
  } finally {
    window.clearTimeout(timeout);
  }
}
