import { AppLink } from "./primitives";
import { useEffect, useRef, useState } from "react";
import { PanelLeft } from "lucide-react";
import { loadResource, resourcePath, sendJson, useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type {
  AlgorithmView, ChemistryCatalogueView, EntrySource, EntryView, RunView, SubmissionView, SubmitRun,
} from "../api.generated";
import type { useComposerDraft } from "../draft";
import { numeric, resolveExecutionBudget, retainCompatibleParameters } from "../parameters";
import { draftSequenceLimit, plainSequence } from "../sequence";
import { AdvancedParameters } from "./AdvancedParameters";
import { Library } from "./Library";
import { ProjectDialog } from "./ProjectDialog";
import type { ProjectAction } from "./ProjectDialog";
import { SequenceEditor } from "./SequenceEditor";
import { Help } from "./primitives";
import type { Navigate } from "./primitives";

export function Composer({ draftState, library, setLibrary, navigate }: {
  draftState: ReturnType<typeof useComposerDraft>;
  library: EntrySource;
  setLibrary: (source: EntrySource) => void;
  navigate: Navigate;
}) {
  const {
    draft, edit, status, flush, id, open, saved, startNew, project,
    settleProject, discardDeletedProject, adoptWorkspaceTitle,
  } = draftState;
  const { resource: catalogue, retry } = useResource<AlgorithmView[]>(apiRoutes.listAlgorithms.path);
  const { resource: chemistry, retry: retryChemistry } =
    useResource<ChemistryCatalogueView>(apiRoutes.listResidueChemistry.path);
  const algorithms = catalogue.status === "ready" ? catalogue.data : [];
  const available = algorithms.filter((algorithm) =>
    algorithm.available && algorithm.versions.some((version) => version.available && version.enabled));
  const selected = available.find((algorithm) => algorithm.id === draft.algorithm);
  const version = selected?.versions.find((candidate) => candidate.available && candidate.enabled);
  const budget = resolveExecutionBudget(version, draft.budget);
  const sequence = plainSequence(draft.sequence);
  const submissionLimit = selected?.max_submission_sequence_length;
  const minimumLength = numeric(version?.specification.min_sequence_length);
  const belowMinimum = sequence != null && minimumLength != null && sequence.length < minimumLength;
  const exceedsLimit = submissionLimit != null && (sequence?.length ?? 0) > submissionLimit;
  const activeRequest = useRef(false);
  const [submitting, setSubmitting] = useState(false);
  const [submissionError, setSubmissionError] = useState("");
  const [parameterNotice, setParameterNotice] = useState("");
  const [drawer, setDrawer] = useState(false);
  const [action, setAction] = useState<ProjectAction>();
  const [refreshRevision, setRefreshRevision] = useState(0);
  const projectTrigger = useRef<HTMLButtonElement>(null);
  const routeRequest = useRef<AbortController | undefined>(undefined);
  const readOnly = project?.source === "example";

  useEffect(() => () => routeRequest.current?.abort(), []);

  function closeProjects() {
    if (!drawer) return;
    setDrawer(false);
    window.requestAnimationFrame(() => projectTrigger.current?.focus({ preventScroll: true }));
  }

  async function openProject(entry: EntryView, options: { editorOnly?: boolean; runId?: string } = {}) {
    if (activeRequest.current) return;
    routeRequest.current?.abort();
    const controller = new AbortController();
    routeRequest.current = controller;
    setSubmissionError("");
    const path = resourcePath(apiRoutes.listEntryRuns.path, "entry_id", entry.id);
    let runId = options.runId;
    if (!runId && !options.editorOnly && entry.source === "example") {
      const preferred = entry.provenance?.preferred_run_id;
      if (typeof preferred === "string") {
        const saved = await loadResource<RunView>(
          resourcePath(apiRoutes.getRun.path, "run_id", preferred), controller,
        );
        if (routeRequest.current !== controller || controller.signal.aborted) return;
        if (saved.status === "ready" && saved.data.entry_id === entry.id && saved.data.status === "completed") {
          runId = saved.data.id;
        }
      }
    }
    if (!runId && !options.editorOnly) {
      const history = await loadResource<RunView[]>(path + "?limit=1", controller);
      if (routeRequest.current !== controller) return;
      if (history.status !== "ready") {
        setSubmissionError("Project could not be opened. Try again.");
        return;
      }
      runId = history.data[0]?.id;
    }
    if (!await open(entry, controller.signal) || routeRequest.current !== controller) return;
    setParameterNotice("");
    closeProjects();
    if (runId) navigate("/workspace/" + runId);
  }

  async function newProject() {
    routeRequest.current?.abort();
    routeRequest.current = undefined;
    if (activeRequest.current || !await startNew()) return;
    setLibrary("user");
    setSubmissionError("");
    setParameterNotice("");
    closeProjects();
  }

  async function applyProjectAction(projectAction: ProjectAction, title: string) {
    const { entry, kind } = projectAction;
    if (!await settleProject(entry.id)) return "Project is still opening. Try again.";
    try {
      if (kind === "rename") {
        const route = apiRoutes.updateEntry;
        const updated = await sendJson<EntryView>(resourcePath(route.path, "entry_id", entry.id), route.method, { title });
        if (!updated.ok) return "Project could not be renamed.";
        adoptWorkspaceTitle(updated.data, true);
      } else {
        const route = apiRoutes.deleteEntry;
        const response = await fetch(resourcePath(route.path, "entry_id", entry.id), {
          method: route.method, cache: "no-store", signal: AbortSignal.timeout(8000),
        });
        if (response.status === 409) return "Finish or cancel active runs before deleting this project.";
        if (!response.ok && response.status !== 404) return "Project could not be deleted.";
        discardDeletedProject(entry.id);
      }
      setRefreshRevision((revision) => revision + 1);
    } finally {
      void flush();
    }
  }

  async function submit() {
    if (!selected || !version || activeRequest.current || !sequence || belowMinimum || exceedsLimit) return;
    if (budget === null) {
      setSubmissionError("Check the Advanced sampling limits.");
      return;
    }
    routeRequest.current?.abort();
    routeRequest.current = undefined;
    activeRequest.current = true;
    setSubmitting(true);
    setSubmissionError("");

    try {
      if (!await flush()) return;
      const entryId = id();
      if (!entryId) return;
      const request: SubmitRun = {
        entry_id: entryId,
        algorithm_id: selected.id,
        implementation_version: version.version,
        parameters: draft.parameters,
        ...(budget ? { budget } : {}),
      };
      const route = apiRoutes.submitRun;
      const result = await sendJson<SubmissionView>(route.path, route.method, request);
      if (result.ok) navigate("/workspace/" + result.data.run.id);
      else if (result.status === 409) setSubmissionError("This algorithm is unavailable.");
      else if (result.status === 422) setSubmissionError("Check the sequence and advanced settings.");
      else setSubmissionError("Unable to start this run.");
    } finally {
      activeRequest.current = false;
      setSubmitting(false);
    }
  }

  const cannotFold = !selected || !sequence || belowMinimum || exceedsLimit || draft.sequence.length > draftSequenceLimit ||
    status === "restoring" || submitting;

  return (
    <div className="composer-shell composer-shell--projects">
      <div className="composer-layout">
        <Library navigate={navigate} source={library} setSource={setLibrary} selectedId={id()}
          expanded={drawer} onClose={closeProjects} onNew={() => void newProject()}
          onOpen={(entry, runId) => void openProject(entry, { runId })}
          onEdit={(entry) => void openProject(entry, { editorOnly: true })}
          onAction={(next) => {
            if (!activeRequest.current) {
              routeRequest.current?.abort();
              routeRequest.current = undefined;
              setAction(next);
            }
          }} savedRevision={saved} refreshRevision={refreshRevision} />
        <main className="composer">
          <header className="composer-mobile-header">
            <h1 tabIndex={-1}><AppLink href="/" navigate={navigate} className="project-home">ProteinLab</AppLink></h1>
            <button ref={projectTrigger} type="button" className="text-action project-drawer-trigger"
              aria-controls="projects" aria-expanded={drawer} onClick={() => { if (drawer) closeProjects(); else setDrawer(true); }}>
              <PanelLeft size={16} aria-hidden="true" /> Projects
            </button>
          </header>
          <fieldset className="composer-fields" disabled={submitting} aria-label="Protein composer">
            <div className="composer-toolbar">
              <label className="name-field">
                <span className="field-label">Name</span>
                <input name="name" className="line-input" value={draft.title}
                  placeholder="Untitled protein" maxLength={200} readOnly={readOnly}
                  onChange={(event) => edit({ ...draft, title: event.target.value })} />
              </label>
              <div className="algorithm-field">
                <div className="field-heading">
                  <label className="field-label" htmlFor="algorithm">Algorithm</label>
                  <Help label="About algorithm availability">Only available algorithms can start a fold.</Help>
                </div>
                <select id="algorithm" className="line-input" aria-describedby="algorithm-status"
                  value={selected?.id ?? ""}
                  onChange={(event) => {
                    const algorithm = event.target.value;
                    const next = available.find((item) => item.id === algorithm)?.versions.find((item) => item.available && item.enabled);
                    const { retained, removed } = retainCompatibleParameters(draft.parameters, version, next);
                    setParameterNotice(removed ? "Incompatible settings reset." : "");
                    edit({ ...draft, algorithm, parameters: retained, budget: undefined });
                  }}>
                  <option value="" disabled>Select an algorithm</option>
                  {algorithms.map((algorithm) => {
                    const usable = available.includes(algorithm);
                    return <option key={algorithm.id} value={algorithm.id} disabled={!usable}>
                      {algorithm.name}{usable ? "" : " (unavailable)"}
                    </option>;
                  })}
                </select>
              </div>
              <div className="composer-actions">
                <AdvancedParameters version={version} parameters={draft.parameters} budget={draft.budget}
                  onBudgetChange={(budget) => {
                    setSubmissionError("");
                    edit({ ...draft, budget });
                  }}
                  onChange={(parameters, resetBudget) => edit({
                    ...draft, parameters, budget: resetBudget ? undefined : draft.budget,
                  })} />
                <button type="button" className="text-action fold-action" disabled={cannotFold}
                  aria-describedby="algorithm-status" onClick={() => void submit()}>
                  {submitting ? "Starting…" : "Fold it"}
                </button>
              </div>
            </div>
            <div className="catalogue-status">
              <p id="algorithm-status" className="muted" role="status">
                {catalogue.status === "loading" && "Loading algorithms…"}
                {catalogue.status === "error" && "Algorithm catalogue unavailable."}
                {catalogue.status === "ready" && available.length === 0 && "No folding algorithms available."}
                {belowMinimum && `This algorithm needs at least ${minimumLength} residues.`}
                {exceedsLimit && `New folds support up to ${submissionLimit} residues.`}
              </p>
              {catalogue.status === "error" && <button type="button" className="text-action" onClick={retry}>Retry</button>}
            </div>
            {submissionError && <p className="sequence-feedback" role="alert">{submissionError}</p>}
            {parameterNotice && <p className="draft-status muted" role="status">{parameterNotice}</p>}
            {!readOnly && status !== "idle" && (
              <div className="draft-status muted">
                <span role="status">
                  {status === "pending" && "Saving draft…"}
                  {status === "restoring" && "Restoring draft…"}
                  {status === "saved" && "Draft saved"}
                  {status === "invalid" && "Draft has unsaved sequence edits."}
                  {status === "error" && "Draft could not be saved."}
                </span>
                {status === "error" && <button type="button" className="text-action" onClick={() => void flush()}>Retry save</button>}
              </div>
            )}
            {readOnly && typeof project.provenance?.source_url === "string" &&
              project.provenance.source_url.startsWith("https://www.rcsb.org/structure/") && (
                <a className="example-source" href={project.provenance.source_url} target="_blank" rel="noreferrer">
                  PDB {String(project.provenance.pdb_id)}
                </a>
            )}
            <SequenceEditor value={draft.sequence} onChange={(value) => edit({ ...draft, sequence: value })} readOnly={readOnly}
              chemistry={chemistry.status === "ready" ? chemistry.data : undefined} />
            {chemistry.status === "error" && (
              <div className="catalogue-status">
                <p role="alert">Amino acid palette unavailable.</p>
                <button type="button" className="text-action" onClick={retryChemistry}>Retry palette</button>
              </div>
            )}
          </fieldset>
        </main>
      </div>
      {action && <ProjectDialog key={action.kind + action.entry.id} action={action} apply={applyProjectAction}
        close={() => setAction(undefined)} />}
    </div>
  );
}
