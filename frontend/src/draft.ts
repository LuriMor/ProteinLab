import { useEffect, useRef, useState } from "react";
import { apiRoutes } from "./api.generated";
import type { EntryCreate, EntryView, ExecutionBudget } from "./api.generated";
import { resourcePath, sendJson } from "./api";
import { draftSequenceLimit, plainSequence } from "./sequence";

export type Draft = {
  title: string;
  sequence: string;
  algorithm: string;
  parameters: ParameterValues;
  budget?: Partial<ExecutionBudget>;
};

export type ParameterValue = string | number | boolean | ParameterValues;
export type ParameterValues = { [name: string]: ParameterValue };

type Journal = { id: string; draft: Draft; saved?: EntryCreate };
type SaveStatus = "idle" | "restoring" | "pending" | "saved" | "error" | "invalid";

const storageKey = "proteinlab.composer.v1";
const emptyDraft: Draft = { title: "", sequence: "", algorithm: "", parameters: {} };
const uuid = /^[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}$/i;

function readJournal(): Journal | undefined {
  try {
    const entry = JSON.parse(sessionStorage.getItem(storageKey) || "null") as Journal | null;
    if (entry && uuid.test(entry.id) && typeof entry.draft?.title === "string" &&
      typeof entry.draft.sequence === "string" && typeof entry.draft.algorithm === "string") {
      return { ...entry, draft: { ...entry.draft, parameters: entry.draft.parameters ?? {} } };
    }
  } catch {
    // The working draft is still usable when storage is unavailable.
  }
}

function remember(entry: Journal) {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(entry));
  } catch {
    // The remote save proceeds even when a local journal cannot be written.
  }
}

function payload(draft: Draft): EntryCreate | undefined {
  const sequence = plainSequence(draft.sequence);
  const title = draft.title.trim() || "Untitled protein";
  if (sequence === undefined || draft.sequence.length > draftSequenceLimit || Array.from(title).length > 200) return;
  return { title, sequence: draft.sequence };
}

function matches(first: EntryCreate | undefined, second: EntryCreate | undefined) {
  return !!first && !!second && first.title === second.title && first.sequence === second.sequence;
}

async function readEntry(id: string, signal?: AbortSignal): Promise<EntryView | undefined> {
  const route = apiRoutes.getEntry;
  const response = await fetch(resourcePath(route.path, "entry_id", id), { cache: "no-store", signal });
  if (response.status === 404) return;
  if (!response.ok) throw new Error("Draft unavailable");
  const envelope = await response.json() as { data: EntryView | null };
  if (!envelope.data || envelope.data.source !== "user") throw new Error("Draft unavailable");
  return envelope.data;
}

export function useComposerDraft() {
  const [initial] = useState(readJournal);
  const journal = useRef(initial);
  const [draft, setDraft] = useState(initial?.draft ?? emptyDraft);
  const [status, setStatus] = useState<SaveStatus>(initial ? "restoring" : "idle");
  const [saved, setSaved] = useState(initial?.saved);
  const [userProject, setUserProject] = useState<EntryView>();
  const [example, setExample] = useState<EntryView>();
  const inflight = useRef<Promise<boolean> | undefined>(undefined);
  const timer = useRef<number | undefined>(undefined);
  const restoring = useRef(!!initial);

  function flush(): Promise<boolean> {
    window.clearTimeout(timer.current);
    if (restoring.current) return Promise.resolve(false);
    if (inflight.current) return inflight.current;

    async function saveLatest() {
      while (journal.current) {
        const entry = journal.current;
        const target = payload(entry.draft);
        if (!target) {
          setStatus("invalid");
          return false;
        }
        if (matches(target, entry.saved)) {
          setStatus("saved");
          return true;
        }
        setStatus("pending");
        const update = apiRoutes.updateEntry;
        const create = apiRoutes.createEntry;
        const entryPath = resourcePath(update.path, "entry_id", entry.id);
        let result = await sendJson<EntryView>(entryPath, entry.saved ? update.method : create.method, target);
        if (!result.ok && !entry.saved && result.status === 409) {
          try {
            const remote = await readEntry(entry.id, AbortSignal.timeout(8000));
            if (remote?.source === "user") result = await sendJson<EntryView>(entryPath, update.method, target);
          } catch {
            // Keep the local draft pending for explicit retry.
          }
        }
        const latest = journal.current;
        if (!latest || latest.id !== entry.id) return false;
        if (!result.ok) {
          setStatus("error");
          return false;
        }
        latest.saved = target;
        remember(latest);
        setSaved(latest.saved);
        setUserProject(result.data);
      }
      return true;
    }

    inflight.current = saveLatest().finally(() => { inflight.current = undefined; });
    return inflight.current;
  }

  useEffect(() => {
    if (!initial) return;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 8000);
    let disposed = false;

    async function restore() {
      try {
        const remote = await readEntry(initial!.id, controller.signal);
        if (disposed) return;
        const active = journal.current;
        if (!active || active.id !== initial!.id) return;
        if (!remote && active.saved) {
          clearUserProject();
          setDraft(emptyDraft);
          restoring.current = false;
          return;
        }
        const wasClean = matches(payload(active.draft), active.saved);
        active.saved = remote ? { title: remote.title, sequence: remote.original_sequence } : undefined;
        setUserProject(remote);
        if (remote && wasClean) {
          active.draft = { ...active.draft, title: remote.title, sequence: remote.original_sequence };
          setDraft(active.draft);
        }
        setSaved(active.saved);
        remember(active);
        restoring.current = false;
        void flush();
      } catch {
        if (disposed) return;
        restoring.current = false;
        setStatus("error");
      } finally {
        window.clearTimeout(timeout);
      }
    }

    void restore();
    return () => {
      disposed = true;
      window.clearTimeout(timeout);
      controller.abort("restore superseded");
    };
  }, [initial]);

  function edit(next: Draft) {
    if (example) {
      setDraft({ ...next, title: example.title, sequence: example.original_sequence });
      return;
    }
    setDraft(next);
    if (!journal.current && !next.title.trim() && !next.sequence.trim()) return;
    const active = { ...journal.current, id: journal.current?.id ?? crypto.randomUUID(), draft: next };
    journal.current = active;
    remember(active);
    window.clearTimeout(timer.current);
    const target = payload(next);
    setStatus(!target ? "invalid" : matches(target, active.saved) ? "saved" : "pending");
    if (target && !matches(target, active.saved)) timer.current = window.setTimeout(() => void flush(), 500);
  }

  async function open(entry: EntryView, signal?: AbortSignal) {
    if (signal?.aborted) return false;
    if (example?.id === entry.id || !example && journal.current?.id === entry.id) return true;
    if (!await flush() || signal?.aborted) return false;
    const next = { ...emptyDraft, title: entry.title, sequence: entry.original_sequence };
    if (entry.source === "example") {
      setExample(entry);
      setDraft(next);
      return true;
    }
    setExample(undefined);
    const savedEntry = { title: entry.title, sequence: entry.original_sequence };
    journal.current = { id: entry.id, draft: next, saved: savedEntry };
    remember(journal.current);
    setDraft(next);
    setSaved(savedEntry);
    setUserProject(entry);
    setStatus("saved");
    return true;
  }

  function clearUserProject() {
    journal.current = undefined;
    window.clearTimeout(timer.current);
    try {
      sessionStorage.removeItem(storageKey);
    } catch {
      // The current in-memory editor can still be cleared.
    }
    setSaved(undefined);
    setUserProject(undefined);
    setStatus("idle");
  }

  async function startNew() {
    if (!await flush()) return false;
    clearUserProject();
    setExample(undefined);
    setDraft(emptyDraft);
    return true;
  }

  async function settleProject(entryId: string) {
    if (journal.current?.id !== entryId) return true;
    if (restoring.current) return false;
    window.clearTimeout(timer.current);
    await inflight.current;
    return true;
  }

  function discardDeletedProject(entryId: string) {
    if (journal.current?.id !== entryId) return;
    clearUserProject();
    if (!example) setDraft(emptyDraft);
  }

  function adoptWorkspaceTitle(entry: EntryView, explicit = false) {
    const active = journal.current;
    if (active?.id !== entry.id || !active.saved) return;
    if (explicit || (active.draft.title.trim() || "Untitled protein") === active.saved.title) {
      active.draft = { ...active.draft, title: entry.title };
      if (!example) setDraft(active.draft);
    }
    active.saved = { ...active.saved, title: entry.title };
    setSaved(active.saved);
    setUserProject(entry);
    remember(active);
  }

  useEffect(() => {
    function saveWhenHidden() {
      if (document.visibilityState === "hidden") void flush();
    }
    document.addEventListener("visibilitychange", saveWhenHidden);
    return () => document.removeEventListener("visibilitychange", saveWhenHidden);
  }, []);

  return {
    draft, edit, status, saved, flush, open, startNew, settleProject, discardDeletedProject, adoptWorkspaceTitle,
    project: example ?? userProject, id: () => example?.id ?? journal.current?.id,
  };
}
