import { useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { useResource, resourcePath } from "../api";
import { apiRoutes } from "../api.generated";
import type { EntryCreate, EntrySource, EntryView, RunView } from "../api.generated";
import { AppLink, Card } from "./primitives";
import type { Navigate } from "./primitives";

const tabs = [
  { source: "example", title: "Examples" },
  { source: "user", title: "Saved" },
] as const;

const pageSize = 50;

export function RunHistory({ entry, navigate, currentRunId }: {
  entry: EntryView; navigate: Navigate; currentRunId?: string;
}) {
  const [offset, setOffset] = useState(0);
  const path = resourcePath(apiRoutes.listEntryRuns.path, "entry_id", entry.id);
  const { resource, retry } = useResource<RunView[]>(path + "?limit=" + pageSize + "&offset=" + offset);

  if (resource.status === "loading") return <p className="muted" role="status">Loading runs…</p>;
  if (resource.status === "error") {
    return <><p role="alert">Runs unavailable.</p><button className="text-action" onClick={retry}>Retry</button></>;
  }

  return (
    <>
      {resource.data.length === 0 && <p className="muted">No runs yet.</p>}
      <ul className="run-list">
        {resource.data.map((run) => (
          <li key={run.id}>
            <AppLink className="text-action run-link" href={"/workspace/" + run.id} navigate={navigate}
              aria-current={run.id === currentRunId ? "page" : undefined}>
              <span>{run.snapshot.algorithm_id} · {new Date(run.created_at).toLocaleString()}</span>
              <span className="muted run-status">{run.status}</span>
              {run.result?.objective && <span className="muted">
                {run.result.objective.total.toLocaleString(undefined, { maximumSignificantDigits: 4 })} reduced
              </span>}
            </AppLink>
          </li>
        ))}
      </ul>
      <Pagination length={resource.data.length} offset={offset} setOffset={setOffset} />
    </>
  );
}

function SavedCard({ entry, navigate, onOpenDraft }: {
  entry: EntryView;
  navigate: Navigate;
  onOpenDraft: (entry: EntryView) => void;
}) {
  const [open, setOpen] = useState(false);

  return (
    <Card>
      <details onToggle={(event) => setOpen(event.currentTarget.open)}>
        <summary>{entry.title}</summary>
        {open && <>
          <button type="button" className="text-action" onClick={() => onOpenDraft(entry)}>Open draft</button>
          <RunHistory entry={entry} navigate={navigate} />
        </>}
      </details>
    </Card>
  );
}

function Pagination({
  length,
  offset,
  setOffset,
}: { length: number; offset: number; setOffset: (offset: number) => void }) {
  if (offset === 0 && length < pageSize) return null;

  return (
    <div className="pager">
      <button className="text-action" disabled={offset === 0} onClick={() => setOffset(offset - pageSize)}>
        Previous
      </button>
      <button className="text-action" disabled={length < pageSize} onClick={() => setOffset(offset + pageSize)}>
        Next
      </button>
    </div>
  );
}

type LibraryActions = {
  onExample: (entry: EntryView) => void;
  canLaunchExample: boolean;
  exampleSequenceLimit?: number | null;
  onOpenDraft: (entry: EntryView) => void;
  savedRevision?: EntryCreate;
};

function ExampleCard({ entry, onExample, available, sequenceLimit }: {
  entry: EntryView;
  onExample: (entry: EntryView) => void;
  available: boolean;
  sequenceLimit?: number | null;
}) {
  const pdb = entry.provenance?.pdb_id;
  const source = entry.provenance?.source_url;
  const tooLong = sequenceLimit != null && entry.sequence_length > sequenceLimit;
  return (
    <Card>
      <button className="text-action example-launch" type="button" disabled={!available || tooLong}
        aria-describedby={!available ? "algorithm-status" : undefined} onClick={() => onExample(entry)}>
        {entry.title}
      </button>
      <p className="muted">{entry.sequence_length} residues</p>
      {tooLong && <p className="muted">New folds support up to {sequenceLimit} residues.</p>}
      {typeof pdb === "string" && typeof source === "string" && source.startsWith("https://www.rcsb.org/structure/") && (
        <a className="example-source" href={source} target="_blank" rel="noreferrer">PDB {pdb}</a>
      )}
    </Card>
  );
}

function EntryList({ source, navigate, onExample, canLaunchExample, exampleSequenceLimit, onOpenDraft, savedRevision }: {
  source: EntrySource;
  navigate: Navigate;
} & LibraryActions) {
  const [offset, setOffset] = useState(0);
  const path = apiRoutes.listEntries.path + "?source=" + source + "&limit=" + pageSize + "&offset=" + offset;
  const { resource, retry } = useResource<EntryView[]>(path, source === "user" ? savedRevision : undefined);

  if (resource.status === "loading") return <p className="muted" role="status">Loading…</p>;
  if (resource.status === "error") {
    return (
      <>
        <p role="alert">{source === "example" ? "Examples unavailable." : "Saved entries unavailable."}</p>
        <button className="text-action" onClick={retry}>Retry</button>
      </>
    );
  }

  return (
    <>
      {resource.data.length === 0 && (
        <p className="muted">{source === "example" ? "No examples yet." : "No saved proteins yet."}</p>
      )}
      {resource.data.map((entry) => source === "user"
        ? <SavedCard key={entry.id} entry={entry} navigate={navigate} onOpenDraft={onOpenDraft} />
        : <ExampleCard key={entry.id} entry={entry} onExample={onExample} available={canLaunchExample}
          sequenceLimit={exampleSequenceLimit} />)}
      <Pagination length={resource.data.length} offset={offset} setOffset={setOffset} />
    </>
  );
}

export function Library({
  source,
  setSource,
  navigate,
  ...actions
}: {
  source: EntrySource;
  setSource: (source: EntrySource) => void;
  navigate: Navigate;
} & LibraryActions) {
  const tablist = useRef<HTMLDivElement>(null);

  function onTabKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    let next: EntrySource;
    switch (event.key) {
      case "ArrowLeft":
      case "ArrowRight":
        next = source === "example" ? "user" : "example";
        break;
      case "Home":
        next = "example";
        break;
      case "End":
        next = "user";
        break;
      default:
        return;
    }
    event.preventDefault();
    setSource(next);
    tablist.current?.querySelector<HTMLButtonElement>("#tab-" + next)?.focus();
  }

  return (
    <aside className="library glass" aria-label="Protein library">
      <div className="library-tabs" role="tablist" aria-label="Protein library" ref={tablist}>
        {tabs.map((tab) => (
          <button
            type="button"
            className="text-action library-tab"
            role="tab"
            id={"tab-" + tab.source}
            key={tab.source}
            aria-controls={"panel-" + tab.source}
            aria-selected={source === tab.source}
            tabIndex={source === tab.source ? 0 : -1}
            onClick={() => setSource(tab.source)}
            onKeyDown={onTabKeyDown}
          >{tab.title}</button>
        ))}
      </div>
      {tabs.map((tab) => (
        <div
          className="library-entries"
          role="tabpanel"
          id={"panel-" + tab.source}
          key={tab.source}
          aria-labelledby={"tab-" + tab.source}
          hidden={source !== tab.source}
          tabIndex={0}
        >
          {source === tab.source && <EntryList source={source} navigate={navigate} {...actions} />}
        </div>
      ))}
    </aside>
  );
}
