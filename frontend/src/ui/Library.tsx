import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { Dna, Plus, Search } from "lucide-react";
import { loadResource, useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type { ActiveRunView, EntryCreate, EntrySource, EntryView } from "../api.generated";
import { AppLink } from "./primitives";
import type { Navigate } from "./primitives";
import { ProjectCard } from "./ProjectCard";
import type { ProjectAction } from "./ProjectDialog";
import { MolecularThumbnail } from "./MolecularThumbnail";
import "./project-sidebar.css";

const tabs = [
  { source: "example", title: "Examples" },
  { source: "user", title: "Saved" },
] as const;
const pageSize = 50;
function Pagination({
  length, offset, setOffset,
}: { length: number; offset: number; setOffset: (offset: number) => void }) {
  if (offset === 0 && length < pageSize) return null;
  return (
    <div className="pager">
      <button className="text-action" type="button" disabled={offset === 0}
        onClick={() => setOffset(offset - pageSize)}>Previous</button>
      <button className="text-action" type="button" disabled={length < pageSize}
        onClick={() => setOffset(offset + pageSize)}>Next</button>
    </div>
  );
}

type ProjectListProps = {
  selectedId?: string;
  onOpen: (entry: EntryView, runId?: string) => void;
  onEdit: (entry: EntryView) => void;
  onAction: (action: ProjectAction) => void;
  savedRevision?: EntryCreate;
  refreshRevision: number;
};

function useActiveRuns(enabled: boolean, search: string, revision: unknown) {
  const [activeRuns, setActiveRuns] = useState<ActiveRunView[]>([]);
  useEffect(() => {
    if (!enabled) return;
    const path = apiRoutes.listActiveRuns.path + (search ? "?" + new URLSearchParams({ search }) : "");
    let current = true;
    let controller: AbortController;
    let timer: number | undefined;

    async function read() {
      controller = new AbortController();
      const reply = await loadResource<ActiveRunView[]>(path, controller);
      if (!current) return;
      if (reply.status === "ready") setActiveRuns(reply.data);
      timer = window.setTimeout(read, document.hidden ? 5000 : 2000);
    }

    void read();
    return () => {
      current = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [enabled, search, revision]);
  return activeRuns;
}

function EntryList({
  source, search, selectedId, onOpen, onEdit, onAction, savedRevision, refreshRevision,
}: { source: EntrySource; search: string } & ProjectListProps) {
  const [offset, setOffset] = useState(0);
  const query = new URLSearchParams({ source, limit: String(pageSize), offset: String(offset) });
  if (search) query.set("search", search);
  const revision = useMemo(() => ({ savedRevision, refreshRevision }), [savedRevision, refreshRevision]);
  const { resource, retry } = useResource<EntryView[]>(
    apiRoutes.listEntries.path + "?" + query, source === "user" ? revision : undefined,
  );
  const activeRuns = useActiveRuns(source === "user", search, revision);
  const activeProjects = new Set(activeRuns.map((run) => run.entry.id));

  return (
    <>
      {activeRuns.map((run) => (
        <ProjectCard key={run.id} entry={run.entry} selected={run.entry.id === selectedId} activeRun={run}
          thumbnail={<MolecularThumbnail sequence={run.entry.sequence} />}
          onOpen={() => onOpen(run.entry, run.id)} />
      ))}
      {resource.status === "loading" && <p className="muted" role="status">Loading projects…</p>}
      {resource.status === "error" && <>
        <p role="alert">Projects unavailable.</p>
        <button className="text-action" type="button" onClick={retry}>Retry</button>
      </>}
      {resource.status === "ready" && <>
        {!resource.data.length && !activeRuns.length && <p className="muted">{search ? "No matching projects."
          : source === "example" ? "No examples yet." : "No saved projects yet."}</p>}
        {resource.data.filter((entry) => !activeProjects.has(entry.id)).map((entry) => (
          <ProjectCard key={entry.id} entry={entry} selected={entry.id === selectedId}
            thumbnail={entry.sequence ? <MolecularThumbnail sequence={entry.sequence} /> : undefined}
            onOpen={() => onOpen(entry)} onEdit={() => onEdit(entry)}
            onRename={entry.source === "user" ? () => onAction({ kind: "rename", entry, trigger: document.activeElement as HTMLElement }) : undefined}
            onDelete={entry.source === "user" ? () => onAction({ kind: "delete", entry, trigger: document.activeElement as HTMLElement }) : undefined} />
        ))}
        <Pagination length={resource.data.length} offset={offset} setOffset={setOffset} />
      </>}
    </>
  );
}

export function Library({ source, setSource, expanded, onClose, onNew, navigate, ...projects }: {
  navigate: Navigate;
  source: EntrySource;
  setSource: (source: EntrySource) => void;
  expanded: boolean;
  onClose: () => void;
  onNew: () => void;
} & ProjectListProps) {
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const tablist = useRef<HTMLDivElement>(null);
  const drawer = useRef<HTMLElement>(null);

  useEffect(() => {
    const wait = window.setTimeout(() => setSearch(query.trim()), 180);
    return () => window.clearTimeout(wait);
  }, [query]);

  useEffect(() => {
    if (!expanded) return;
    const controls = drawer.current;
    const target = controls?.querySelector<HTMLElement>('.project-card[data-selected="true"] .project-card-open')
      ?? controls?.querySelector<HTMLElement>(".project-search");
    target?.focus({ preventScroll: true });
  }, [expanded]);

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
    <aside className="project-sidebar" id="projects" aria-label="Projects" data-expanded={expanded} ref={drawer}
      onKeyDown={(event) => {
        if (event.key === "Escape" && expanded && !event.defaultPrevented && !document.querySelector("dialog[open]")) {
          event.preventDefault();
          onClose();
        }
      }}>
      <div className="project-sidebar-header">
        <div className="project-brand">
          <h1 tabIndex={-1}><AppLink href="/" navigate={navigate} className="project-home"><Dna size={22} aria-hidden="true" />ProteinLab</AppLink></h1>
          <button className="text-action project-new" type="button" onClick={() => { setQuery(""); onNew(); }}>
            <Plus size={16} aria-hidden="true" /> New Project
          </button>
        </div>
        <label className="project-search-field">
          <Search size={16} aria-hidden="true" />
          <input className="project-search" type="search" aria-label="Search projects" placeholder="Search projects"
            maxLength={200} value={query} onChange={(event) => setQuery(event.target.value)} />
        </label>
        <div className="library-tabs" role="tablist" aria-label="Project lists" ref={tablist}>
          {tabs.map((tab) => (
            <button type="button" className="text-action library-tab" role="tab"
              id={"tab-" + tab.source} key={tab.source} aria-controls={"panel-" + tab.source}
              aria-selected={source === tab.source} tabIndex={source === tab.source ? 0 : -1}
              onClick={() => setSource(tab.source)} onKeyDown={onTabKeyDown}>{tab.title}</button>
          ))}
        </div>
      </div>
      {tabs.map((tab) => (
        <div className="project-list" role="tabpanel" id={"panel-" + tab.source} key={tab.source}
          aria-labelledby={"tab-" + tab.source} hidden={source !== tab.source} tabIndex={0}>
          {source === tab.source && <EntryList key={source + "-" + search} source={source} search={search} {...projects} />}
        </div>
      ))}
    </aside>
  );
}
