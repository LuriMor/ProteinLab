import { useLayoutEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { EntryView } from "../api.generated";
import { dismissModalOnBackdrop } from "./primitives";

export type ProjectAction = {
  kind: "rename" | "delete";
  entry: EntryView;
  trigger: HTMLElement | null;
};

export function ProjectDialog({ action, apply, close }: {
  action: ProjectAction;
  apply: (action: ProjectAction, title: string) => Promise<string | undefined>;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [title, setTitle] = useState(action.entry.title);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const committing = useRef(false);
  const rename = action.kind === "rename";

  useLayoutEffect(() => {
    if (dialog.current && !dialog.current.open) dialog.current.showModal();
  }, []);

  async function confirm(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (committing.current || rename && !title.trim()) return;
    committing.current = true;
    setBusy(true);
    setMessage("");
    try {
      const error = await apply(action, title.trim());
      if (error) setMessage(error);
      else dialog.current?.close();
    } catch {
      setMessage("Project could not be updated.");
    } finally {
      committing.current = false;
      setBusy(false);
    }
  }

  return (
    <dialog ref={dialog} className="modal glass project-dialog" aria-labelledby="project-dialog-title"
      aria-describedby={rename ? undefined : "project-dialog-warning"}
      onCancel={(event) => { if (committing.current) event.preventDefault(); }}
      onClick={(event) => { if (!committing.current) dismissModalOnBackdrop(event); }}
      onClose={() => {
        close();
        if (action.trigger?.isConnected) action.trigger.focus({ preventScroll: true });
      }}>
      <h2 id="project-dialog-title">{rename ? "Rename project" : "Delete project"}</h2>
      <form className="project-dialog-form" onSubmit={(event) => void confirm(event)}>
        <div className="modal-body">
          {rename ? <label className="project-dialog-name">
            Name
            <input className="line-input" value={title} maxLength={200} disabled={busy}
              onChange={(event) => setTitle(event.target.value)} />
          </label> : <p id="project-dialog-warning">Delete {action.entry.title} and its run history?</p>}
          {message && <p role="alert">{message}</p>}
        </div>
        <div className="project-dialog-actions modal-footer">
          <button className="text-action" type="button" disabled={busy} onClick={() => dialog.current?.close()}>Cancel</button>
          <button className="text-action project-confirm" type="submit" disabled={busy || rename && !title.trim()}>
            {rename ? "Rename" : "Delete project"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
