import type { ReactNode } from "react";
import { ArrowRight, Pencil, Trash2 } from "lucide-react";
import type { EntryView } from "../api.generated";

const projectDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

export function ProjectCard({ entry, thumbnail, selected, onOpen, onRename, onDelete }: {
  entry: EntryView;
  thumbnail?: ReactNode;
  selected: boolean;
  onOpen: () => void;
  onRename?: () => void;
  onDelete?: () => void;
}) {
  return (
    <article className="project-card" data-selected={selected}>
      <button className="project-card-open" type="button" aria-label={"Open " + entry.title} aria-pressed={selected}
        onClick={onOpen}>
        <span className="project-thumbnail">{thumbnail}</span>
        <span className="project-card-text">
          <span className="project-card-title">{entry.title}</span>
          <time dateTime={entry.created_at}>{projectDate.format(new Date(entry.created_at))}</time>
        </span>
        <ArrowRight className="project-open-arrow" size={17} aria-hidden="true" />
      </button>
      {(onRename || onDelete) && <div className="project-card-actions">
        {onRename && <button className="text-action" type="button" aria-label={"Rename " + entry.title} onClick={onRename}>
          <Pencil size={16} aria-hidden="true" />
        </button>}
        {onDelete && <button className="text-action" type="button" aria-label={"Delete " + entry.title} onClick={onDelete}>
          <Trash2 size={16} aria-hidden="true" />
        </button>}
      </div>}
    </article>
  );
}
