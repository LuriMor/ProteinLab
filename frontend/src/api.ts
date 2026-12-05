import { useEffect, useState } from "react";

type Resource<T> =
  | { status: "loading" }
  | { status: "ready"; data: T }
  | { status: "error"; notFound: boolean };

export function resourcePath(template: string, parameter: string, value: string) {
  return template.replace("{" + parameter + "}", encodeURIComponent(value));
}

export function useResource<T>(path: string) {
  const [result, setResult] = useState<{ path: string; resource: Resource<T> }>();
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let current = true;

    async function load() {
      const timeout = window.setTimeout(() => controller.abort(), 8000);
      let resource: Resource<T>;
      try {
        const response = await fetch(path, { signal, cache: "no-store" });
        if (!response.ok) {
          resource = { status: "error", notFound: response.status === 404 };
        } else {
          const envelope = await response.json() as { success: boolean; data: T | null };
          resource = envelope?.success === true && envelope.data != null
            ? { status: "ready", data: envelope.data }
            : { status: "error", notFound: false };
        }
      } catch {
        resource = { status: "error", notFound: false };
      } finally {
        window.clearTimeout(timeout);
      }
      if (current) setResult({ path, resource });
    }

    void load();
    return () => {
      current = false;
      controller.abort();
    };
  }, [path, attempt]);

  function retry() {
    setResult(undefined);
    setAttempt((previous) => previous + 1);
  }

  const resource: Resource<T> = result?.path === path ? result.resource : { status: "loading" };
  return { resource, retry };
}
