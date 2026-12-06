import { useState } from "react";
import type { ReactNode } from "react";
import { ArrowRight, Pencil, Trash2 } from "lucide-react";
import type { ActiveRunView, EntryView } from "../api.generated";
import { requestRunCancellation } from "./workspace-state";

const projectDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

export function ProjectCard({ entry, thumbnail, selected, onOpen, onEdit, onRename, onDelete, activeRun }: {
  entry: EntryView;
  thumbnail?: ReactNode;
  selected: boolean;
  onOpen: () => void;
  onEdit?: () => void;
  onRename?: () => void;
  onDelete?: () => void;
  activeRun?: ActiveRunView;
}) {
  const [cancellation, setCancellation] = useState<"idle" | "pending" | "failed">("idle");
  const cancelling = cancellation === "pending" || activeRun?.cancel_requested;

  async function cancel() {
    if (!activeRun || cancelling) return;
    setCancellation("pending");
    const response = await requestRunCancellation(activeRun.id);
    if (!response.ok) setCancellation("failed");
  }

  return (
    <article className="project-card" data-selected={selected}>
      <button className="project-card-open" type="button"
        aria-label={activeRun ? `Open ${entry.title} · ${activeRun.algorithm_name} run` : "Open " + entry.title} aria-pressed={selected}
        onClick={onOpen}>
        <span className="project-thumbnail">{thumbnail}</span>
        <span className="project-card-text">
          <span className="project-card-title">{entry.title}</span>
          {activeRun ? <span className="project-card-run">
            <span className="project-card-algorithm">{activeRun.algorithm_name}</span>
            <span className="project-card-status" data-status={activeRun.status}>{activeRun.status === "running" ? "Running" : "Queued"}</span>
          </span> : <time dateTime={entry.created_at}>{projectDate.format(new Date(entry.created_at))}</time>}
        </span>
      </button>
      {activeRun ? <div className="project-card-cancel">
        {cancellation === "failed" && !cancelling && <small role="alert">Cancellation failed.</small>}
        <button className="text-action" type="button" disabled={cancelling}
          onClick={() => void cancel()}>{cancelling ? "Cancelling…" : "Cancel Run"}</button>
      </div> : <div className="project-card-actions">
        {onDelete && <button className="text-action" type="button" aria-label={"Delete " + entry.title} title="Delete project" onClick={onDelete}>
          <Trash2 size={16} aria-hidden="true" />
        </button>}
        {onRename && <button className="text-action" type="button" aria-label={"Rename " + entry.title} title="Rename project" onClick={onRename}>
          <Pencil size={16} aria-hidden="true" />
        </button>}
        <button className="text-action" type="button" aria-label={"Open in editor " + entry.title} title="Open in editor" onClick={onEdit}>
          <ArrowRight size={16} aria-hidden="true" />
        </button>
      </div>}
    </article>
  );
}
