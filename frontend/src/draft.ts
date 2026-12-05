import { useEffect, useRef, useState } from "react";
import { apiRoutes } from "./api.generated";
import type { EntryCreate, EntryView } from "./api.generated";
import { resourcePath, sendJson } from "./api";
import { draftSequenceLimit, plainSequence } from "./sequence";

export type Draft = {
  title: string;
  sequence: string;
  algorithm: string;
  parameters: ParameterValues;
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
        const wasClean = matches(payload(active.draft), active.saved);
        active.saved = remote ? { title: remote.title, sequence: remote.original_sequence } : undefined;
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
    setDraft(next);
    if (!journal.current && !next.title.trim() && !next.sequence.trim() && !next.algorithm) return;
    const active = { ...journal.current, id: journal.current?.id ?? crypto.randomUUID(), draft: next };
    journal.current = active;
    remember(active);
    window.clearTimeout(timer.current);
    const target = payload(next);
    setStatus(!target ? "invalid" : matches(target, active.saved) ? "saved" : "pending");
    if (target && !matches(target, active.saved)) timer.current = window.setTimeout(() => void flush(), 500);
  }

  async function open(entry: EntryView) {
    if (entry.source !== "user" || journal.current?.id === entry.id) return;
    if (!await flush()) return;
    const next = { ...emptyDraft, title: entry.title, sequence: entry.original_sequence };
    const savedEntry = { title: entry.title, sequence: entry.original_sequence };
    journal.current = { id: entry.id, draft: next, saved: savedEntry };
    remember(journal.current);
    setDraft(next);
    setSaved(savedEntry);
    setStatus("saved");
  }

  async function startNew() {
    if (!await flush()) return;
    journal.current = undefined;
    try {
      sessionStorage.removeItem(storageKey);
    } catch {
      // The current in-memory editor can still be cleared.
    }
    setDraft(emptyDraft);
    setSaved(undefined);
    setStatus("idle");
  }

  function adoptWorkspaceTitle(entry: EntryView) {
    const active = journal.current;
    if (active?.id !== entry.id || !active.saved) return;
    if ((active.draft.title.trim() || "Untitled protein") === active.saved.title) {
      active.draft = { ...active.draft, title: entry.title };
      setDraft(active.draft);
    }
    active.saved = { ...active.saved, title: entry.title };
    setSaved(active.saved);
    remember(active);
  }

  useEffect(() => {
    function saveWhenHidden() {
      if (document.visibilityState === "hidden") void flush();
    }
    document.addEventListener("visibilitychange", saveWhenHidden);
    return () => document.removeEventListener("visibilitychange", saveWhenHidden);
  }, []);

  return { draft, edit, status, saved, flush, open, startNew, adoptWorkspaceTitle, id: () => journal.current?.id };
}
