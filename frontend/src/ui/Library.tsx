import { useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { useResource, resourcePath } from "../api";
import { apiRoutes } from "../api.generated";
import type { EntrySource, EntryView, RunView } from "../api.generated";
import { AppLink, Card } from "./primitives";
import type { Navigate } from "./primitives";

const tabs = [
  { source: "example", title: "Examples" },
  { source: "user", title: "Saved" },
] as const;

const pageSize = 50;

function RunHistory({ entry, navigate }: { entry: EntryView; navigate: Navigate }) {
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
            <AppLink className="text-action run-link" href={"/workspace/" + run.id} navigate={navigate}>
              <span>{run.snapshot.algorithm_id} · {run.snapshot.implementation_version}</span>
              <span className="muted run-status">{run.status}</span>
            </AppLink>
          </li>
        ))}
      </ul>
      <Pagination length={resource.data.length} offset={offset} setOffset={setOffset} />
    </>
  );
}

function SavedCard({ entry, navigate }: { entry: EntryView; navigate: Navigate }) {
  const [open, setOpen] = useState(false);

  return (
    <Card>
      <details onToggle={(event) => setOpen(event.currentTarget.open)}>
        <summary>{entry.title}</summary>
        {open && <RunHistory entry={entry} navigate={navigate} />}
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

function EntryList({ source, navigate }: { source: EntrySource; navigate: Navigate }) {
  const [offset, setOffset] = useState(0);
  const path = apiRoutes.listEntries.path + "?source=" + source + "&limit=" + pageSize + "&offset=" + offset;
  const { resource, retry } = useResource<EntryView[]>(path);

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
        ? <SavedCard key={entry.id} entry={entry} navigate={navigate} />
        : <Card key={entry.id}><h3>{entry.title}</h3><p className="muted">{entry.sequence_length} residues</p></Card>)}
      <Pagination length={resource.data.length} offset={offset} setOffset={setOffset} />
    </>
  );
}

export function Library({
  source,
  setSource,
  navigate,
}: {
  source: EntrySource;
  setSource: (source: EntrySource) => void;
  navigate: Navigate;
}) {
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
          {source === tab.source && <EntryList source={source} navigate={navigate} />}
        </div>
      ))}
    </aside>
  );
}
