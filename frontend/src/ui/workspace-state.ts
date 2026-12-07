import { useEffect, useRef, useState } from "react";
import { loadResource, resourcePath, sendJson } from "../api";
import { apiRoutes } from "../api.generated";
import type { AlgorithmVersionView, EntryView, RunView } from "../api.generated";
import { object } from "../parameters";

export function isActive(run: RunView) {
  return run.status === "queued" || run.status === "running";
}

export function requestRunCancellation(runId: string) {
  const { path, method } = apiRoutes.cancelRun;
  return sendJson<RunView>(resourcePath(path, "run_id", runId), method, {});
}

export async function findCompatibleRun(
  entry: Pick<EntryView, "id" | "sequence">,
  algorithm: string,
  version: AlgorithmVersionView,
  controller: AbortController,
) {
  const specification = version.specification;
  const science = object(specification.science);
  const datasets = object(science.datasets);
  const path = resourcePath(apiRoutes.listEntryRuns.path, "entry_id", entry.id);
  const limit = 50;

  function compatible(run: RunView) {
    const snapshot = run.snapshot;
    const savedDatasets = snapshot.science.datasets ?? {};
    return run.entry_id === entry.id && (run.status === "completed" || isActive(run)) &&
      snapshot.sequence === entry.sequence && snapshot.algorithm_id === algorithm &&
      snapshot.implementation_version === version.version &&
      snapshot.parameter_schema_version === specification.parameter_schema_version &&
      snapshot.default_policy_version === specification.default_policy_version &&
      snapshot.science.chemistry === science.chemistry && snapshot.science.geometry === science.geometry &&
      snapshot.science.score === science.score && Object.keys(savedDatasets).length === Object.keys(datasets).length &&
      Object.entries(savedDatasets).every(([key, value]) => datasets[key] === value) &&
      Array.isArray(specification.representations) && specification.representations.includes(snapshot.representation);
  }

  for (let offset = 0; ; offset += limit) {
    const response = await loadResource<RunView[]>(`${path}?limit=${limit}&offset=${offset}`, controller);
    if (response.status !== "ready") throw new Error("Run history unavailable");
    const prior = response.data.find(compatible);
    if (prior || response.data.length < limit) return prior;
  }
}

export function useRunStatus(runId: string) {
  const [run, setRun] = useState<RunView>();
  const [error, setError] = useState<"missing" | "unavailable">();
  const [revision, setRevision] = useState(0);
  const retry = () => setRevision((previous) => previous + 1);

  useEffect(() => {
    const path = resourcePath(apiRoutes.getRun.path, "run_id", runId);
    let controller: AbortController | undefined;
    let timer: number | undefined;
    let current = true;

    async function read() {
      controller = new AbortController();
      const response = await loadResource<RunView>(path, controller);
      if (!current) return;
      if (response.status !== "ready") {
        if (response.status === "error") {
          setError(response.notFound ? "missing" : "unavailable");
          if (response.notFound) setRun(undefined);
          else timer = window.setTimeout(read, 2500);
        }
        return;
      }
      setRun(response.data);
      setError(undefined);
      if (isActive(response.data)) {
        timer = window.setTimeout(read, document.hidden ? 2500 : 750);
      }
    }

    setError(undefined);
    void read();
    return () => {
      current = false;
      window.clearTimeout(timer);
      controller?.abort();
    };
  }, [runId, revision]);
  return { run: run?.id === runId ? run : undefined, error, retry };
}

export function useRunElapsedMs(run: RunView) {
  const startedAt = run.status === "running" && run.started_at ? Date.parse(run.started_at) : NaN;
  const [now, setNow] = useState<number>();

  useEffect(() => {
    if (!Number.isFinite(startedAt)) return;
    const tick = () => setNow(Date.now());
    tick();
    const timer = window.setInterval(tick, 1000);
    document.addEventListener("visibilitychange", tick);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", tick);
    };
  }, [run.id, startedAt]);

  if (!Number.isFinite(startedAt)) return run.elapsed_ms;
  return Math.floor(Math.max(0, (now ?? Date.now()) - startedAt) / 1000) * 1000;
}

export function useWorkspaceTitle(entry: EntryView, onTitleSaved: (entry: EntryView) => void) {
  const [title, setTitle] = useState(entry.title);
  const [status, setStatus] = useState<"saved" | "saving" | "error" | "invalid">("saved");
  const latest = useRef(entry.title);
  const saved = useRef(entry.title);
  const timer = useRef<number | undefined>(undefined);
  const request = useRef<Promise<boolean> | undefined>(undefined);
  const callback = useRef(onTitleSaved);
  callback.current = onTitleSaved;

  function flush(): Promise<boolean> {
    window.clearTimeout(timer.current);
    if (request.current) return request.current;
    async function saveTitle() {
      while (latest.current.trim() !== saved.current) {
        const title = latest.current.trim();
        if (!title) {
          setStatus("invalid");
          return false;
        }
        setStatus("saving");
        const { path, method } = apiRoutes.updateEntry;
        const response = await sendJson<EntryView>(resourcePath(path, "entry_id", entry.id), method, { title }, true);
        if (!response.ok) {
          setStatus("error");
          return false;
        }
        saved.current = response.data.title;
        if (latest.current.trim() === title && saved.current !== title) {
          latest.current = saved.current;
          setTitle(saved.current);
        }
        callback.current(response.data);
      }
      setStatus("saved");
      return true;
    }
    request.current = saveTitle().finally(() => { request.current = undefined; });
    return request.current;
  }

  function edit(value: string) {
    latest.current = value;
    setTitle(value);
    window.clearTimeout(timer.current);
    const normalized = value.trim();
    setStatus(!normalized ? "invalid" : normalized === saved.current ? "saved" : "saving");
    if (normalized && normalized !== saved.current) {
      timer.current = window.setTimeout(() => void flush(), 500);
    }
  }

  useEffect(() => {
    function saveOnHide() {
      if (document.hidden && latest.current.trim()) void flush();
    }
    document.addEventListener("visibilitychange", saveOnHide);
    return () => {
      document.removeEventListener("visibilitychange", saveOnHide);
      window.clearTimeout(timer.current);
      if (latest.current.trim() && latest.current.trim() !== saved.current) void flush();
    };
  }, [entry.id]);

  return { title, status, edit, flush };
}
