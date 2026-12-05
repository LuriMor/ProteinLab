import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { resourcePath, sendJson, useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type {
  AlgorithmView, AlgorithmVersionView, ArtifactView, EntryView, RunAnalysisView, RunView, SubmissionView, SubmitRun,
} from "../api.generated";
import { object, parameterProperties, retainCompatibleParameters } from "../parameters";
import { AdvancedParameters } from "./AdvancedParameters";
import { RunHistory } from "./Library";
import { RunMolecule } from "./RunMolecule";
import type { RunMoleculeHandle, WorkspaceColoring, WorkspaceRepresentation, WorkspaceSelectionMode } from "./RunMolecule";
import { WorkspaceResults } from "./WorkspaceResults";
import { number } from "./workspace-plots";
import { findCompatibleRun, isActive, useRunStatus, useWorkspaceTitle } from "./workspace-state";
import { AppLink } from "./primitives";
import type { Navigate } from "./primitives";
import "./workspace.css";

type DisplayOptions = {
  representation: WorkspaceRepresentation;
  coloring: WorkspaceColoring;
  selectionMode: WorkspaceSelectionMode;
};

const defaultDisplay: DisplayOptions = {
  representation: "ball-and-stick", coloring: "element", selectionMode: "residue",
};

type Panel = "controls" | "results";

function Back({ navigate }: { navigate: Navigate }) {
  return (
    <AppLink href="/" navigate={navigate} className="text-action back-link">
      <span aria-hidden="true">←</span> Back
    </AppLink>
  );
}

function Placeholder({ navigate, children }: { navigate: Navigate; children: ReactNode }) {
  return (
    <div className="workspace">
      <aside className="workspace-controls glass" aria-label="Workspace controls">
        <Back navigate={navigate} />
        <h1 tabIndex={-1}>Workspace</h1>
      </aside>
      <main className="workspace-model" aria-label="Model"><div className="workspace-message">{children}</div></main>
    </div>
  );
}

function enabledVersion(algorithm: AlgorithmView | undefined) {
  return algorithm?.available ? algorithm.versions.find((version) => version.available && version.enabled) : undefined;
}

function scalarParameters(parameters: Record<string, unknown>) {
  return Object.fromEntries(Object.entries(parameters).flatMap(([key, value]) =>
    typeof value === "string" || typeof value === "number" || typeof value === "boolean"
      ? [[key, value] as const] : [],
  ));
}

function UsedInputs({ run, version }: { run: RunView; version?: AlgorithmVersionView }) {
  const snapshot = run.snapshot;
  const schema = parameterProperties(version);
  return (
    <details className="workspace-details">
      <summary>Used inputs</summary>
      <dl className="run-metrics">
        <dt>Solver version</dt><dd>{snapshot.implementation_version}</dd>
        <dt>Defaults</dt><dd>{snapshot.default_policy_version}</dd>
        <dt>Seed</dt><dd>{String(snapshot.seed)}</dd>
        <dt>Representation</dt><dd>{snapshot.representation}</dd>
        <dt>Evaluation cap</dt><dd>{number(snapshot.budget.max_evaluations)}</dd>
        <dt>Time cap</dt><dd>{number(snapshot.budget.max_wall_ms / 1000)} s</dd>
        {Object.entries(snapshot.parameters).map(([name, value]) => {
          const property = object(schema[name]);
          const label = typeof property.title === "string" ? property.title : name;
          const reducedTemperature = snapshot.algorithm_id === "remc" &&
            (name === "cold_temperature" || name === "hot_temperature");
          const unit = typeof property.unit === "string" ? " " + property.unit : reducedTemperature ? " reduced" : "";
          return <div className="metric-row" key={name}><dt>{label}</dt>
            <dd>{typeof value === "object" ? JSON.stringify(value) : String(value)}{unit}</dd></div>;
        })}
      </dl>
    </details>
  );
}

function ViewControls({ display, setDisplay, molecule }: {
  display: DisplayOptions;
  setDisplay: (value: DisplayOptions) => void;
  molecule: { current: RunMoleculeHandle | null };
}) {
  return (
    <fieldset className="view-controls">
      <legend className="field-label">View</legend>
      <label>Representation
        <select className="line-input" value={display.representation}
          onChange={(event) => setDisplay({ ...display, representation: event.target.value as WorkspaceRepresentation })}>
          <option value="ball-and-stick">Ball and stick</option>
          <option value="backbone">Backbone</option>
        </select>
      </label>
      <label>Color
        <select className="line-input" value={display.coloring}
          onChange={(event) => setDisplay({ ...display, coloring: event.target.value as WorkspaceColoring })}>
          <option value="element">Element</option>
          <option value="sequence">Sequence</option>
        </select>
      </label>
      <label>Selection
        <select className="line-input" value={display.selectionMode}
          onChange={(event) => setDisplay({ ...display, selectionMode: event.target.value as WorkspaceSelectionMode })}>
          <option value="residue">Single residue</option>
          <option value="range">Residue range</option>
        </select>
      </label>
      <div className="workspace-actions">
        <button type="button" className="text-action" onClick={() => molecule.current?.fit()}>Fit model</button>
        <button type="button" className="text-action" onClick={() => molecule.current?.clearSelection()}>Clear selection</button>
      </div>
    </fieldset>
  );
}

function StructureDownloads({ run }: { run: RunView }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const structures = run.result?.artifacts.filter((artifact) => artifact.kind === "structure") ?? [];

  async function download(artifact: ArtifactView) {
    setBusy(true);
    setError("");
    try {
      const path = resourcePath(resourcePath(apiRoutes.downloadArtifact.path, "run_id", run.id), "artifact_id", artifact.id);
      const response = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(8000) });
      if (!response.ok) throw new Error("Structure download failed");
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = `proteinlab-${run.id}.${artifact.format}`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch {
      setError("Structure download unavailable.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="workspace-downloads">
      <div className="workspace-actions">
        {structures.map((artifact) => (
          <button key={artifact.id} type="button" className="text-action" disabled={busy}
            onClick={() => void download(artifact)}>
            Download {artifact.format === "mmcif" ? "mmCIF" : artifact.format.toUpperCase()}
          </button>
        ))}
        <button type="button" className="text-action" disabled>PDF unavailable</button>
      </div>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}

function RunControls({
  run, entry, navigate, onTitleSaved, refreshRun, display, setDisplay, hasModel, molecule,
}: {
  run: RunView;
  entry: EntryView;
  navigate: Navigate;
  onTitleSaved: (entry: EntryView) => void;
  refreshRun: () => void;
  display: DisplayOptions;
  setDisplay: (value: DisplayOptions) => void;
  hasModel: boolean;
  molecule: { current: RunMoleculeHandle | null };
}) {
  const { title, edit, status: titleStatus, flush } = useWorkspaceTitle(entry, onTitleSaved);
  const { resource: catalogue, retry: retryCatalogue } = useResource<AlgorithmView[]>(apiRoutes.listAlgorithms.path);
  const algorithms = catalogue.status === "ready" ? catalogue.data : [];
  const current = algorithms.find((algorithm) => algorithm.id === run.snapshot.algorithm_id);
  const recordedVersion = current?.versions.find((version) => version.version === run.snapshot.implementation_version);
  const availableVersion = enabledVersion(current);
  const canSubmitCurrent = availableVersion?.version === recordedVersion?.version && !!recordedVersion;
  const [parameters, setParameters] = useState(() => scalarParameters(run.requested.parameters ?? {}));
  const [settingsChanged, setSettingsChanged] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const request = useRef(false);
  const submission = useRef<AbortController | undefined>(undefined);
  const active = isActive(run);
  const sameSequence = entry.sequence === run.snapshot.sequence;
  const editable = entry.source === "user";

  useEffect(() => () => submission.current?.abort(), []);

  async function go(path: string) {
    if (!editable || await flush()) navigate(path);
  }

  async function cancel() {
    if (!active || request.current) return;
    request.current = true;
    setBusy(true);
    setNotice("");
    const { path, method } = apiRoutes.cancelRun;
    const response = await sendJson<RunView>(resourcePath(path, "run_id", run.id), method, {});
    request.current = false;
    setBusy(false);
    if (!response.ok && response.status !== 409) setNotice("Cancellation could not be requested.");
    refreshRun();
  }

  async function submit(version: AlgorithmVersionView, algorithm: string, values: Record<string, unknown>) {
    if (request.current || !sameSequence || active) return;
    request.current = true;
    const controller = new AbortController();
    submission.current = controller;
    setBusy(true);
    setNotice("");
    try {
      if (editable && !await flush()) return;
      const sameSolver = algorithm === run.snapshot.algorithm_id;
      let restored: RunView | undefined;
      if (!sameSolver) {
        try {
          restored = await findCompatibleRun(entry, algorithm, version, controller);
        } catch {
          if (!controller.signal.aborted) setNotice("Run history unavailable. Try switching again.");
          return;
        }
      }
      if (controller.signal.aborted) return;
      const inputs = sameSolver ? run.snapshot : restored?.snapshot;
      const body: SubmitRun = {
        entry_id: entry.id,
        algorithm_id: algorithm,
        implementation_version: version.version,
        parameters: restored?.snapshot.parameters ?? values,
        seed: inputs?.seed ?? run.snapshot.seed,
        ...(inputs ? { budget: inputs.budget, representation: inputs.representation } : {}),
        ...(editable ? { new_entry: { title: title.trim(), sequence: run.snapshot.sequence } } : {}),
      };
      const { path, method } = apiRoutes.submitRun;
      const submitted = await sendJson<SubmissionView>(path, method, body);
      if (controller.signal.aborted) return;
      if (!submitted.ok) {
        if (submitted.status === 409 && editable) {
          const check = await fetch(resourcePath(apiRoutes.getEntry.path, "entry_id", entry.id), {
            cache: "no-store", signal: AbortSignal.timeout(8000),
          });
          const updated = check.ok ? (await check.json() as { data: EntryView }).data : null;
          if (updated && updated.sequence !== run.snapshot.sequence) {
            setNotice("Draft sequence changed. Open the draft to fold it.");
            return;
          }
        }
        setNotice(submitted.status === 422 ? "Check the folding settings." : "Unable to start this run.");
        return;
      }
      if (submitted.data.run.id !== run.id) navigate("/workspace/" + submitted.data.run.id);
      else {
        setNotice("Compatible run reused.");
        setSettingsChanged(false);
      }
    } catch {
      if (!controller.signal.aborted) setNotice("Unable to start this run.");
    } finally {
      request.current = false;
      if (submission.current === controller) submission.current = undefined;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <>
      <Back navigate={(path) => void go(path)} />
      {editable ? (
        <h1 tabIndex={-1} className="workspace-title">
          <input className="line-input" aria-label="Run title" placeholder="Protein name" maxLength={200} value={title}
            onBlur={() => void flush()} onChange={(event) => edit(event.target.value)} />
        </h1>
      ) : <h1 tabIndex={-1}>{entry.title}</h1>}
      {editable && titleStatus !== "saved" && (
        <div className="workspace-actions">
          <p className="muted" role="status">{titleStatus === "saving" ? "Saving title…" :
            titleStatus === "invalid" ? "Enter a title." : "Title could not be saved."}</p>
          {titleStatus === "error" && <button className="text-action" type="button" onClick={() => void flush()}>Retry title</button>}
        </div>
      )}
      <label className="workspace-algorithm">
        <span className="field-label">Algorithm</span>
        <select className="line-input" value={run.snapshot.algorithm_id}
          disabled={busy || active || !sameSequence || catalogue.status !== "ready"} onChange={(event) => {
            const candidate = algorithms.find((algorithm) => algorithm.id === event.target.value);
            const next = enabledVersion(candidate);
            if (!candidate || !next) return;
            const { retained } = retainCompatibleParameters(parameters, recordedVersion, next);
            void submit(next, candidate.id, retained);
          }}>
          {!current && <option value={run.snapshot.algorithm_id}>{run.snapshot.algorithm_id}</option>}
          {algorithms.map((item) => <option key={item.id} value={item.id} disabled={!enabledVersion(item)}>
            {item.name}{!enabledVersion(item) && item.id !== run.snapshot.algorithm_id ? " (unavailable)" : ""}
          </option>)}
        </select>
      </label>
      {catalogue.status === "error" && <button type="button" className="text-action" onClick={retryCatalogue}>Retry catalogue</button>}
      <UsedInputs run={run} version={recordedVersion} />
      {!sameSequence ? (
        <p className="muted">Draft sequence changed. Open the draft to fold it.</p>
      ) : (
        <div className="workspace-actions">
          {recordedVersion && <AdvancedParameters version={recordedVersion} parameters={parameters}
            onChange={(values) => { setParameters(values); setSettingsChanged(true); }} />}
          {settingsChanged && canSubmitCurrent && !active && (
            <button type="button" className="text-action" disabled={busy}
              onClick={() => void submit(recordedVersion!, run.snapshot.algorithm_id, parameters)}>Apply settings</button>
          )}
        </div>
      )}
      {active && (
        <button type="button" className="text-action" disabled={busy || run.cancel_requested}
          onClick={() => void cancel()}>{run.cancel_requested ? "Cancelling…" : "Cancel run"}</button>
      )}
      {(run.status === "cancelled" || run.status === "failed") && sameSequence && canSubmitCurrent && (
        <button type="button" className="text-action" disabled={busy}
          onClick={() => void submit(recordedVersion!, run.snapshot.algorithm_id, run.snapshot.parameters)}>Retry run</button>
      )}
      {notice && <p role="status">{notice}</p>}
      {hasModel && <ViewControls display={display} setDisplay={setDisplay} molecule={molecule} />}
      <StructureDownloads run={run} />
      <RunHistoryDisclosure entry={entry} navigate={(path) => void go(path)} currentRunId={run.id} />
    </>
  );
}

function RunHistoryDisclosure({ entry, navigate, currentRunId }: {
  entry: EntryView; navigate: Navigate; currentRunId: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <details className="workspace-details" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>Run history</summary>
      {open && <RunHistory entry={entry} navigate={navigate} currentRunId={currentRunId} />}
    </details>
  );
}

function WorkspaceView({ run, navigate, error, retryRun, onTitleSaved }: {
  run: RunView;
  navigate: Navigate;
  error?: "missing" | "unavailable";
  retryRun: () => void;
  onTitleSaved: (entry: EntryView) => void;
}) {
  const { resource: entry, retry: retryEntry } = useResource<EntryView>(
    resourcePath(apiRoutes.getEntry.path, "entry_id", run.entry_id),
  );
  const { resource: analysis, retry: retryAnalysis } = useResource<RunAnalysisView>(run.status === "completed"
    ? resourcePath(apiRoutes.getRunAnalysis.path, "run_id", run.id) : null);
  const model = analysis.status === "ready" ? analysis.data : undefined;
  const [display, setDisplay] = useState(defaultDisplay);
  const [panel, setPanel] = useState<Panel>();
  const mobileButtons = useRef<HTMLDivElement>(null);
  const backRequest = useRef<HTMLAnchorElement>(null);
  const molecule = useRef<RunMoleculeHandle>(null);

  function closePanel() {
    mobileButtons.current?.querySelector<HTMLButtonElement>("[aria-expanded='true']")?.focus();
    setPanel(undefined);
  }

  return (
    <div className="workspace workspace--run" onKeyDown={(event) => {
      if (event.key === "Escape" && panel && !event.defaultPrevented &&
        event.target instanceof Element && event.target.closest(".workspace-controls, .workspace-results, .workspace-mobile")) {
        closePanel();
      }
    }}>
      <div className="workspace-mobile glass" ref={mobileButtons}>
        <a href="/" className="text-action" onClick={(event) => {
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          if (backRequest.current) {
            event.preventDefault();
            backRequest.current.click();
          }
        }}>Back</a>
        {(["controls", "results"] as const).map((item) => (
          <button className="text-action" key={item} type="button" aria-controls={"workspace-" + item}
            aria-expanded={item === panel} onClick={() => setPanel((current) => current === item ? undefined : item)}>
            {item === "controls" ? "Controls" : "Results"}
          </button>
        ))}
      </div>
      <aside className="workspace-controls glass" id="workspace-controls" aria-label="Workspace controls"
        data-expanded={panel === "controls"} ref={(element) => {
          backRequest.current = element?.querySelector<HTMLAnchorElement>("a.back-link") ?? null;
        }}>
        {entry.status === "ready" ? (
          <RunControls run={run} entry={entry.data} navigate={navigate} onTitleSaved={onTitleSaved}
            refreshRun={retryRun} display={display} setDisplay={setDisplay} hasModel={!!model} molecule={molecule} />
        ) : (
          <>
            <Back navigate={navigate} />
            <h1 tabIndex={-1}>Workspace</h1>
            {entry.status === "error" && <button type="button" className="text-action" onClick={retryEntry}>Retry entry</button>}
          </>
        )}
      </aside>
      <main className="workspace-model" aria-label="Model">
        {model ? (
          <RunMolecule key={model.run_id} analysis={model} ref={molecule}
            representation={display.representation} coloring={display.coloring} selectionMode={display.selectionMode} />
        ) : (
          <>
            <div className="workspace-sequence glass" tabIndex={0} aria-label="Run sequence" role="region">
              {run.snapshot.sequence}
            </div>
            <div className="workspace-message">
              {run.status === "completed" && analysis.status === "loading" && <p role="status">Loading saved backbone…</p>}
              {run.status === "completed" && analysis.status === "error" && (
                <>
                  <p role="alert">{analysis.responseStatus === 410 ? "Saved structure is missing or corrupted." : "Saved structure unavailable."}</p>
                  <button type="button" className="text-action" onClick={retryAnalysis}>Retry structure</button>
                </>
              )}
              {run.status === "queued" && <p role="status">Waiting for the folding worker…</p>}
              {run.status === "running" && <p role="status">Folding…</p>}
              {run.status === "failed" && <p role="alert">Folding failed.</p>}
              {run.status === "cancelled" && <p role="status">Run cancelled.</p>}
            </div>
          </>
        )}
      </main>
      <aside className="workspace-results glass" id="workspace-results" aria-label="Results" data-expanded={panel === "results"}>
        {error && <div className="workspace-actions">
          <p role="alert">Run status unavailable.</p>
          <button type="button" className="text-action" onClick={retryRun}>Retry status</button>
        </div>}
        <WorkspaceResults run={run} analysis={model} />
      </aside>
    </div>
  );
}

function RunWorkspace({ runId, navigate, onTitleSaved }: {
  runId: string; navigate: Navigate; onTitleSaved: (entry: EntryView) => void;
}) {
  const { run, error, retry } = useRunStatus(runId);
  if (run) return <WorkspaceView run={run} navigate={navigate} error={error} retryRun={retry} onTitleSaved={onTitleSaved} />;
  return (
    <Placeholder navigate={navigate}>
      {!error ? <p className="muted" role="status">Loading run…</p>
        : error === "missing" ? <p role="status">Run not found.</p>
        : <><p role="alert">Run unavailable.</p><button className="text-action" onClick={retry}>Retry</button></>}
    </Placeholder>
  );
}

export function Workspace({ runId, navigate, onTitleSaved }: {
  runId?: string; navigate: Navigate; onTitleSaved: (entry: EntryView) => void;
}) {
  if (runId) return <RunWorkspace key={runId} runId={runId} navigate={navigate} onTitleSaved={onTitleSaved} />;
  return <Placeholder navigate={navigate}><p className="muted">No run selected.</p></Placeholder>;
}
