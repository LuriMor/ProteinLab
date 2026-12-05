import type { ReactNode } from "react";
import { resourcePath, useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type { EntryView, RunView } from "../api.generated";
import { AppLink } from "./primitives";
import type { Navigate } from "./primitives";

function WorkspaceTitle({ entryId }: { entryId: string }) {
  const path = resourcePath(apiRoutes.getEntry.path, "entry_id", entryId);
  const { resource } = useResource<EntryView>(path);
  return <h1 tabIndex={-1}>{resource.status === "ready" ? resource.data.title : "Workspace"}</h1>;
}

function WorkspaceShell({
  navigate,
  run,
  children,
}: {
  navigate: Navigate;
  run?: RunView;
  children: ReactNode;
}) {
  return (
    <div className="workspace">
      <aside className="workspace-controls glass" aria-label="Workspace controls">
        <AppLink href="/" navigate={navigate} className="text-action back-link">
          <span aria-hidden="true">←</span> Back
        </AppLink>
        {run ? <WorkspaceTitle entryId={run.entry_id} /> : <h1 tabIndex={-1}>Workspace</h1>}
        {run && <p className="muted">{run.snapshot.algorithm_id} · {run.snapshot.implementation_version}</p>}
      </aside>
      <main className="workspace-model" aria-label="Model">
        {run && (
          <div className="workspace-sequence glass" tabIndex={0} aria-label="Run sequence" role="region">
            {run.snapshot.sequence}
          </div>
        )}
        <div className="workspace-message">{children}</div>
      </main>
      {run && (
        <aside className="workspace-results glass" aria-label="Results">
          <h2>Run status</h2>
          <p className="run-status" role="status">{run.status}</p>
        </aside>
      )}
    </div>
  );
}

function RunWorkspace({ runId, navigate }: { runId: string; navigate: Navigate }) {
  const path = resourcePath(apiRoutes.getRun.path, "run_id", runId);
  const { resource, retry } = useResource<RunView>(path);

  if (resource.status === "ready") {
    const run = resource.data;
    return (
      <WorkspaceShell navigate={navigate} run={run}>
        <p className="muted">{run.result ? "Structure display unavailable." : "No structure available."}</p>
      </WorkspaceShell>
    );
  }

  return (
    <WorkspaceShell navigate={navigate}>
      {resource.status === "loading" ? (
        <p className="muted" role="status">Loading run…</p>
      ) : resource.notFound ? (
        <p role="status">Run not found.</p>
      ) : (
        <>
          <p role="alert">Run unavailable.</p>
          <button className="text-action" onClick={retry}>Retry</button>
        </>
      )}
    </WorkspaceShell>
  );
}

export function Workspace({ runId, navigate }: { runId?: string; navigate: Navigate }) {
  if (runId) return <RunWorkspace runId={runId} navigate={navigate} />;
  return <WorkspaceShell navigate={navigate}><p className="muted">No run selected.</p></WorkspaceShell>;
}
