import { useState } from "react";
import type { MouseEvent, ReactNode } from "react";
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
  const [cancelRevealed, setCancelRevealed] = useState(false);
  const cancelling = cancellation === "pending" || activeRun?.cancel_requested;
  const failed = cancellation === "failed" && !cancelling;
  const status = activeRun?.status === "running" ? "Running" : "Queued";

  async function cancel(event: MouseEvent<HTMLButtonElement>) {
    if (!activeRun || cancelling) return;
    if (event.detail > 0 && window.matchMedia("(hover: none)").matches && !cancelRevealed) {
      setCancelRevealed(true);
      return;
    }
    setCancellation("pending");
    const response = await requestRunCancellation(activeRun.id);
    if (!response.ok) setCancellation("failed");
  }

  return (
    <article className="project-card" data-selected={selected}>
      <button className="project-card-open" type="button"
        aria-label={activeRun ? `Open ${entry.title} · ${activeRun.algorithm_name} run` : "Open " + entry.title} aria-pressed={selected}
        aria-description={activeRun ? status : undefined}
        onClick={onOpen}>
        <span className="project-thumbnail">{thumbnail}</span>
        <span className="project-card-text">
          <span className="project-card-title">{entry.title}</span>
          {activeRun ? <span className="project-card-algorithm" role={failed ? "alert" : undefined}>
            {failed ? "Cancellation failed." : activeRun.algorithm_name}
          </span> : <time dateTime={entry.created_at}>{projectDate.format(new Date(entry.created_at))}</time>}
        </span>
      </button>
      {activeRun ? <button className="text-action project-card-run-control" type="button" disabled={cancelling}
        data-revealed={cancelRevealed} aria-label={cancelling ? "Cancelling…" : "Cancel Run"}
        onBlur={() => setCancelRevealed(false)} onClick={(event) => void cancel(event)}>
        <span className="project-card-status" data-status={activeRun.status} aria-hidden="true">{status}</span>
        <span className="project-card-cancel" aria-hidden="true">{cancelling ? "Cancelling…" : "Cancel Run"}</span>
      </button> : <div className="project-card-actions">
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
