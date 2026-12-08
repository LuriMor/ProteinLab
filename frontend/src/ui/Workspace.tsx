import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { ArrowLeft, Check, ChevronDown, Download, FileBox, FileCode, FileText, Focus, Pencil, Scan } from "lucide-react";
import { resourcePath, sendJson, useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type {
  AlgorithmView, AlgorithmVersionView, EntryView, HybridModelView, ReferenceModelView, RunAnalysisView,
  RunReferenceView, RunView,
  SubmissionView, SubmitRun,
} from "../api.generated";
import {
  object, parameterGroups, parameterProperties, parameterProperty, parameterValues, retainCompatibleParameters,
} from "../parameters";
import { AdvancedParameters } from "./AdvancedParameters";
import { caspStageModels, isCasp } from "./casp-folding";
import { isModelStage, modelStages } from "./hybrid-stages";
import { nativeEngineName } from "./native-folding";
import { ReferenceModelStatus, ReferenceResults } from "./ReferenceResults";
import { RunMolecule } from "./RunMolecule";
import type {
  ReferenceColoring, RunMoleculeHandle, WorkspaceLayer, WorkspaceRepresentation, WorkspaceSelectionMode,
} from "./RunMolecule";
import { WorkspaceResults } from "./WorkspaceResults";
import { useRunReference } from "./use-run-reference";
import { number } from "./workspace-plots";
import { workspaceModelPath } from "./workspace-models";
import type { WorkspaceViewMode } from "./workspace-models";
import { findCompatibleRun, isActive, requestRunCancellation, useRunStatus, useWorkspaceTitle } from "./workspace-state";
import { AppLink, ModalAction } from "./primitives";
import type { Navigate } from "./primitives";
import "./workspace.css";

type DisplayOptions = {
  representation: WorkspaceRepresentation;
  coloring: ReferenceColoring;
  selectionMode: WorkspaceSelectionMode;
  showHydrogenBonds: boolean;
  showDisulfideBonds: boolean;
};

const defaultDisplay: DisplayOptions = {
  representation: "cartoon", coloring: "element", selectionMode: "residue",
  showHydrogenBonds: false, showDisulfideBonds: false,
};
const savedDisplay = new Map<string, Record<"proteinlab" | "reference", DisplayOptions>>();
const displayCacheLimit = 16;

type Panel = "controls" | "results";

const foldingStages: Record<string, string> = {
  casp_preparation: "Preparing sequence",
  casp_search_sequences: "Searching related sequences",
  casp_build_alignment: "Building alignment",
  casp_guidance: "Preparing structural guidance",
  casp_generate_guidance: "Generating structural guidance",
  casp_fragment_initialization: "Sampling conformations",
  casp_fragment_bootstrap: "Sampling conformations",
  casp_pair_embedding: "Sampling conformations",
  casp_sampling: "Sampling conformations",
  casp_selection: "Optimizing structure",
  casp_refinement: "Optimizing structure",
  casp_export: "Validating structure",
  casp_validate_structure: "Validating structure",
};

function Back({ navigate }: { navigate: Navigate }) {
  return (
    <AppLink href="/workspace" navigate={navigate} className="text-action back-link">
      <ArrowLeft size={16} aria-hidden="true" /> Back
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

function UsedInputs({ run, version }: { run: RunView; version?: AlgorithmVersionView }) {
  const snapshot = run.snapshot;
  const schema = parameterProperties(version);
  const applied = object(object(run.result?.metrics?.guidance_inputs).value);
  const geometry = object(applied.geometry);
  const guidance = object(object(run.result?.metrics?.guidance).value);
  const preparation = object(applied.preparation);
  const pairSeed = object(applied.pair_seed);
  const selection = object(applied.archive_selection);
  const fusion = object(applied.fragment_fusion);
  function row(name: string, value: unknown, properties: Record<string, unknown>, group?: string) {
    const property = parameterProperty(properties[name], version);
    const label = typeof property.title === "string" ? property.title : name;
    const reducedTemperature = (snapshot.algorithm_id === "remc" || group === "replica_exchange") &&
      (name === "cold_temperature" || name === "hot_temperature");
    const unit = typeof property.unit === "string" ? " " + property.unit : reducedTemperature ? " reduced" : "";
    return <div className="metric-row" key={group ? group + "." + name : name}>
      <dt>{group ? (parameterGroups[group] ?? group) + " · " : ""}{label}</dt>
      <dd>{String(value)}{unit}</dd>
    </div>;
  }
  return (
    <ModalAction title="Used inputs">
      <dl className="run-metrics">
        <dt>Solver version</dt><dd>{snapshot.implementation_version}</dd>
        <dt>Defaults</dt><dd>{snapshot.default_policy_version}</dd>
        <dt>Seed</dt><dd>{String(snapshot.seed)}</dd>
        <dt>Representation</dt><dd>{snapshot.representation}</dd>
        {!nativeEngineName(snapshot.algorithm_id) && <><dt>Evaluation cap</dt><dd>{number(snapshot.budget.max_evaluations)}</dd></>}
        <dt>Time cap</dt><dd>{number(snapshot.budget.max_wall_ms / 1000)} s</dd>
        {typeof geometry.status === "string" && <>
          <dt>Applied guidance</dt><dd>{
            guidance.mode === "fragment_metric_fusion" ? "Prepared fragment fusion" :
              geometry.status === "ready" ? "Learned pair geometry" :
                guidance.mode === "classical_fallback" ? "Classical folding" : "Unavailable"
          }</dd>
          {typeof geometry.search_input_failure === "string" && <>
            <dt>Input fallback</dt><dd>{geometry.search_input_failure}</dd>
          </>}
          {typeof geometry.geometry_sha256 === "string" && <>
            <dt>Pair geometry</dt><dd title={geometry.geometry_sha256}>{geometry.geometry_sha256.slice(0, 12)}</dd>
          </>}
          {typeof fusion.packet_sha256 === "string" && <>
            <dt>Fused restraints</dt><dd title={fusion.packet_sha256}>{fusion.packet_sha256.slice(0, 12)}</dd>
          </>}
          {([["Alignment", "alignment"], ["Secondary structure", "secondary"], ["Fragment bank", "fragments"]] as const)
            .map(([label, key]) => {
              const input = object(preparation[key]);
              const digest = typeof input.sha256 === "string" ? input.sha256 : undefined;
              const status = typeof input.status === "string" ? input.status.replace(/[-_]/g, " ") : undefined;
              return <div className="metric-row" key={key}><dt>{label}</dt>
                <dd title={digest}>{[status, digest?.slice(0, 12)].filter(Boolean).join(" · ") || "Unavailable"}</dd>
              </div>;
            })}
          <dt>Pair embedding</dt><dd>{typeof pairSeed.status === "string" ? pairSeed.status.replaceAll("_", " ") : "Skipped"}</dd>
          <dt>Learned distance ranking</dt><dd>{typeof selection.edges === "number" ? number(selection.edges) + " pairs" : "Skipped"}</dd>
        </>}
        {Object.entries(snapshot.parameters).flatMap(([name, value]) => value && typeof value === "object"
          ? Object.entries(object(value)).map(([field, child]) =>
            row(field, child, object(parameterProperty(schema[name], version).properties), name))
          : [row(name, value, schema)])}
      </dl>
    </ModalAction>
  );
}

function ViewControls({ display, setDisplay, molecule, reference }: {
  display: DisplayOptions;
  setDisplay: (value: DisplayOptions) => void;
  molecule: { current: RunMoleculeHandle | null };
  reference?: ReferenceModelView;
}) {
  return (
    <fieldset className="view-controls">
      <legend className="field-label">View</legend>
      <label>Representation
        <select className="line-input" aria-label="Representation" value={display.representation}
          onChange={(event) => setDisplay({ ...display, representation: event.target.value as WorkspaceRepresentation })}>
          <option value="ball-and-stick">Ball and stick</option>
          <option value="backbone">Backbone</option>
          <option value="cartoon">Cartoon</option>
          <option value="cartoon-and-atoms">Cartoon + atoms</option>
        </select>
      </label>
      <label>Color
        <select className="line-input" aria-label="Color" value={display.coloring}
          onChange={(event) => setDisplay({ ...display, coloring: event.target.value as DisplayOptions["coloring"] })}>
          <option value="element">Element</option>
          <option value="sequence">Sequence</option>
          <option value="secondary-structure">Secondary structure</option>
          {!!reference?.ca_plddt?.length && <option value="plddt">pLDDT</option>}
        </select>
      </label>
      {!reference && <label>Backbone H-bonds
        <input type="checkbox" checked={display.showHydrogenBonds}
          onChange={(event) => setDisplay({ ...display, showHydrogenBonds: event.target.checked })} />
      </label>}
      {!reference && <label>Disulfide bonds
        <input type="checkbox" checked={display.showDisulfideBonds}
          onChange={(event) => setDisplay({ ...display, showDisulfideBonds: event.target.checked })} />
      </label>}
      <label>Selection
        <select className="line-input" aria-label="Selection" value={display.selectionMode}
          onChange={(event) => setDisplay({ ...display, selectionMode: event.target.value as WorkspaceSelectionMode })}>
          <option value="residue">Single residue</option>
          <option value="range">Residue range</option>
        </select>
      </label>
      <div className="workspace-actions">
        <button type="button" className="text-action" onClick={() => molecule.current?.fit()}>
          <Focus size={15} aria-hidden="true" /> Fit model
        </button>
        <button type="button" className="text-action" onClick={() => molecule.current?.clearSelection()}>
          <Scan size={15} aria-hidden="true" /> Clear selection
        </button>
      </div>
    </fieldset>
  );
}

function saveDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function formatLabel(format: string) {
  return format === "mmcif" ? "mmCIF" : format.toUpperCase();
}

function StructureDownloads({ run, stageModel, reportStage, showProteinLab, reference }: {
  run: RunView;
  stageModel?: HybridModelView;
  reportStage?: RunAnalysisView["model_stage"];
  showProteinLab: boolean;
  reference?: ReferenceModelView;
}) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const menu = useRef<HTMLDetailsElement>(null);
  const options = useRef<HTMLDivElement>(null);
  const [menuOpen, setMenuOpen] = useState(false);

  useLayoutEffect(() => {
    const list = options.current;
    const trigger = menu.current?.querySelector("summary");
    if (!menuOpen || !list || !trigger) return;
    list.showPopover();
    function position() {
      if (!list || !trigger) return;
      const bounds = trigger.getBoundingClientRect();
      const gap = 8;
      list.style.width = `${Math.min(bounds.width, innerWidth - 2 * gap)}px`;
      list.style.maxHeight = `${Math.max(0, innerHeight - 2 * gap)}px`;
      const above = Math.max(0, bounds.top - 2 * gap);
      const below = Math.max(0, innerHeight - bounds.bottom - 2 * gap);
      const placeBelow = list.offsetHeight <= below || below >= above;
      list.style.maxHeight = `${Math.min(224, placeBelow ? below : above)}px`;
      list.style.left = `${Math.max(gap, Math.min(bounds.left, innerWidth - list.offsetWidth - gap))}px`;
      const top = placeBelow ? bounds.bottom + gap : bounds.top - list.offsetHeight - gap;
      list.style.top = `${Math.max(gap, Math.min(top, innerHeight - list.offsetHeight - gap))}px`;
    }
    function outside(event: PointerEvent) {
      if (event.target instanceof Node && !menu.current?.contains(event.target)) setMenuOpen(false);
    }
    position();
    const observer = new ResizeObserver(position);
    observer.observe(list);
    observer.observe(trigger);
    window.addEventListener("scroll", position, true);
    window.addEventListener("resize", position);
    window.addEventListener("pointerdown", outside);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", position, true);
      window.removeEventListener("resize", position);
      window.removeEventListener("pointerdown", outside);
      list.hidePopover();
    };
  }, [menuOpen]);

  const structures = !showProteinLab ? [] : stageModel ? [stageModel.pdb, ...(stageModel.mmcif ? [stageModel.mmcif] : [])]
    : run.snapshot.algorithm_id === "hybrid" ? []
      : run.result?.artifacts.filter((artifact) => artifact.kind === "structure") ?? [];

  function closeMenu() {
    if (!menu.current?.open) return;
    setMenuOpen(false);
    menu.current.querySelector("summary")?.focus({ preventScroll: true });
  }

  async function download(path: string, filename: string, pdf = false) {
    closeMenu();
    setBusy(true);
    setError("");
    try {
      const response = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(pdf ? 20000 : 8000) });
      if (!response.ok || (pdf && response.headers.get("content-type")?.split(";")[0] !== "application/pdf")) {
        throw new Error("Download failed");
      }
      saveDownload(await response.blob(), filename);
    } catch {
      setError(pdf ? "PDF report download unavailable." : "Structure download unavailable.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="workspace-downloads">
      <details ref={menu} open={menuOpen} className="workspace-download-menu" onKeyDown={(event) => {
        if (event.key === "Escape" && menu.current?.open) {
          event.preventDefault();
          closeMenu();
        }
      }}>
        <summary className="text-action" aria-expanded={menuOpen} onClick={(event) => {
          event.preventDefault();
          setMenuOpen((previous) => !previous);
        }}><Download size={16} aria-hidden="true" /> Download
          <ChevronDown size={14} aria-hidden="true" /></summary>
        <div ref={options} className="workspace-download-options" popover="manual">
          {structures.map((artifact) => {
            const Icon = artifact.format === "mmcif" ? FileCode : FileBox;
            const path = resourcePath(resourcePath(apiRoutes.downloadArtifact.path, "run_id", run.id), "artifact_id", artifact.id);
            const native = artifact.schema_version === "native-engine-pdb-v1";
            const suffix = native ? "-native" : stageModel ? "-" + stageModel.stage : "";
            const filename = `proteinlab-${run.id}${suffix}.${artifact.format}`;
            return (
              <button key={artifact.id} type="button" className="text-action" disabled={busy}
                onClick={() => void download(path, filename)}> <Icon size={16} aria-hidden="true" />
                {native ? "Original engine PDB" : formatLabel(artifact.format)}
              </button>
            );
          })}
          {reference && <button type="button" className="text-action" onClick={() => {
            closeMenu();
            saveDownload(new Blob([reference.structure_text]), `proteinlab-reference-${reference.id}.${reference.format}`);
          }}>
            <FileBox size={16} aria-hidden="true" /> Reference {formatLabel(reference.format)}
          </button>}
          <button type="button" className="text-action" disabled={!reportStage || busy} onClick={() => {
            if (!reportStage) return;
            const path = resourcePath(apiRoutes.downloadRunReport.path, "run_id", run.id);
            void download(path + "?stage=" + reportStage, `proteinlab-${run.id}-${reportStage}.pdf`, true);
          }}>
            <FileText size={16} aria-hidden="true" /> PDF
          </button>
        </div>
      </details>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}

type HybridStageControls = {
  requested: string | null;
  stage: HybridModelView["stage"];
  models: HybridModelView[];
  fallback: boolean;
};

function RunControls({
  run, entry, navigate, onTitleSaved, refreshRun, display, setDisplay, hasModel, molecule, stages, stageModel,
  reportStage, selectStage, showProteinLab, referenceView, reference,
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
  stages?: HybridStageControls;
  stageModel?: HybridModelView;
  reportStage?: RunAnalysisView["model_stage"];
  selectStage: (stage: string) => void;
  showProteinLab: boolean;
  referenceView: boolean;
  reference?: ReferenceModelView;
}) {
  const { title, edit, status: titleStatus, flush } = useWorkspaceTitle(entry, onTitleSaved);
  const { resource: catalogue, retry: retryCatalogue } = useResource<AlgorithmView[]>(apiRoutes.listAlgorithms.path);
  const algorithms = catalogue.status === "ready" ? catalogue.data : [];
  const current = algorithms.find((algorithm) => algorithm.id === run.snapshot.algorithm_id);
  const submissionLimit = current?.max_submission_sequence_length;
  const exceedsLimit = submissionLimit != null && run.snapshot.sequence.length > submissionLimit;
  const recordedVersion = current?.versions.find((version) => version.version === run.snapshot.implementation_version);
  const availableVersion = enabledVersion(current);
  const canSubmitCurrent = availableVersion?.version === recordedVersion?.version && !!recordedVersion;
  const [parameters, setParameters] = useState(() => parameterValues(run.requested.parameters ?? {}));
  const [settingsChanged, setSettingsChanged] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [editingTitle, setEditingTitle] = useState(false);
  const editNameButton = useRef<HTMLButtonElement>(null);
  const request = useRef(false);
  const submission = useRef<AbortController | undefined>(undefined);
  const active = isActive(run);
  const sameSequence = entry.sequence === run.snapshot.sequence;
  const appliedGuidance = object(object(run.result?.metrics?.guidance).value);
  const missingGuidance = run.failure_code === "hybrid_guidance_unavailable";
  const classicalFallback = run.snapshot.algorithm_id === "casp-hybrid" && appliedGuidance.mode === "classical_fallback";
  const editable = entry.source === "user";

  useEffect(() => () => submission.current?.abort(), []);

  async function go(path: string) {
    if (!editable || await flush()) navigate(path);
  }

  function finishTitle(returnFocus = false) {
    void flush();
    if (!title.trim()) return;
    setEditingTitle(false);
    if (returnFocus) window.requestAnimationFrame(() => editNameButton.current?.focus());
  }

  async function cancel() {
    if (!active || request.current) return;
    request.current = true;
    setBusy(true);
    setNotice("");
    const response = await requestRunCancellation(run.id);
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
      const limit = algorithms.find((item) => item.id === algorithm)?.max_submission_sequence_length;
      if (!restored && limit != null && run.snapshot.sequence.length > limit) {
        setNotice(exceedsLimit ? "No compatible saved run for this algorithm." : `New folds support up to ${limit} residues.`);
        return;
      }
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
      <div className="workspace-name">
        <h1 tabIndex={-1} className="workspace-title">
          {editable && editingTitle ? (
            <input className="line-input" aria-label="Run title" placeholder="Protein name" maxLength={200} value={title}
              autoFocus onBlur={() => finishTitle()} onChange={(event) => edit(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === "Escape") {
                  event.preventDefault();
                  finishTitle(true);
                }
              }} />
          ) : editable ? title : entry.title}
        </h1>
        {editable && !editingTitle && <button ref={editNameButton} type="button" className="text-action workspace-edit-name"
          aria-label="Edit protein name" onClick={() => setEditingTitle(true)}>
          <Pencil size={16} aria-hidden="true" />
        </button>}
      </div>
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
      {missingGuidance && <p className="sequence-feedback" role="alert">
        This older Hybrid run could not finish. Run the current version to retry.
      </p>}
      {classicalFallback && <p className="sequence-feedback" role="status">
        This run completed with classical folding.
      </p>}
      {!active && sameSequence && availableVersion && !canSubmitCurrent && !exceedsLimit && (
        <button type="button" className="text-action" disabled={busy}
          onClick={() => void submit(availableVersion, run.snapshot.algorithm_id, {})}>
          Run current version
        </button>
      )}
      {catalogue.status === "error" && <button type="button" className="text-action" onClick={retryCatalogue}>Retry catalogue</button>}
      <div className="workspace-settings-actions">
        <UsedInputs run={run} version={recordedVersion} />
        {sameSequence && recordedVersion && <AdvancedParameters version={recordedVersion} parameters={parameters}
          onChange={(values) => { setParameters(values); setSettingsChanged(true); }} />}
      </div>
      {exceedsLimit && <p className="muted">New folds support up to {submissionLimit} residues.</p>}
      {!sameSequence ? (
        <p className="muted">Draft sequence changed. Open the draft to fold it.</p>
      ) : settingsChanged && canSubmitCurrent && !active && !exceedsLimit && (
        <button type="button" className="text-action" disabled={busy}
          onClick={() => void submit(recordedVersion!, run.snapshot.algorithm_id, parameters)}>Apply settings</button>
      )}
      {active && (
        <button type="button" className="text-action" disabled={busy || run.cancel_requested}
          onClick={() => void cancel()}>{run.cancel_requested ? "Cancelling…" : "Cancel run"}</button>
      )}
      {(run.status === "cancelled" || run.status === "failed") && sameSequence && canSubmitCurrent && !exceedsLimit && (
        <button type="button" className="text-action" disabled={busy}
          onClick={() => void submit(recordedVersion!, run.snapshot.algorithm_id, run.snapshot.parameters)}>Retry run</button>
      )}
      {notice && <p role="status">{notice}</p>}
      {stages && (
        <label className="workspace-algorithm">
          <span className="field-label">Model stage</span>
          <select className="line-input" value={stages.stage} onChange={(event) => selectStage(event.target.value)}>
            {Object.entries(modelStages).filter(([stage]) =>
              !isCasp(run.snapshot.algorithm_id) || stages.models.some((model) => model.stage === stage)
            ).map(([stage, label]) => {
              const available = stages.models.some((model) => model.stage === stage);
              return <option key={stage} value={stage} disabled={!available}>
                {label}{available ? "" : " (unavailable)"}
              </option>;
            })}
          </select>
        </label>
      )}
      {stages?.fallback && <p className="muted" role="status">
        {(isModelStage(stages.requested) ? modelStages[stages.requested] : "Requested stage") + " unavailable. Showing optimized backbone."}
      </p>}
      {hasModel && <ViewControls display={display} setDisplay={setDisplay} molecule={molecule}
        reference={referenceView ? reference : undefined} />}
      <StructureDownloads key={stageModel?.stage ?? "default"} run={run} stageModel={stageModel}
        reportStage={reportStage} showProteinLab={showProteinLab} reference={reference} />
    </>
  );
}

function WorkspaceView({
  run, selectedStage, view, navigate, error, retryRun, onTitleSaved,
}: {
  run: RunView;
  selectedStage: string | null;
  view: WorkspaceViewMode;
  navigate: Navigate;
  error?: "missing" | "unavailable";
  retryRun: () => void;
  onTitleSaved: (entry: EntryView) => void;
}) {
  const { resource: entry, retry: retryEntry } = useResource<EntryView>(
    resourcePath(apiRoutes.getEntry.path, "entry_id", run.entry_id),
  );
  const hybrid = run.snapshot.algorithm_id === "hybrid";
  const analysisPath = run.status === "completed" ? resourcePath(apiRoutes.getRunAnalysis.path, "run_id", run.id) : null;
  const { resource: backbone, retry: retryBackbone } = useResource<RunAnalysisView>(analysisPath);
  const baseModel = backbone.status === "ready" ? backbone.data : undefined;
  const availableModels = baseModel?.hybrid?.models ?? caspStageModels(run);
  const known = (hybrid || availableModels) && isModelStage(selectedStage) ? selectedStage : "backbone";
  const omitted = availableModels && !availableModels.some((model) => model.stage === known);
  const stage = omitted ? "backbone" : known;
  const { resource: alternate, retry: retryAlternate } = useResource<RunAnalysisView>(
    analysisPath && stage !== "backbone" ? analysisPath + "?stage=" + stage : null,
  );
  const analysis = stage === "backbone" ? backbone : alternate;
  const retryAnalysis = stage === "backbone" ? retryBackbone : retryAlternate;
  const model = analysis.status === "ready" ? analysis.data : undefined;
  const [lastModel, setLastModel] = useState<RunAnalysisView>();
  useEffect(() => { if (model) setLastModel(model); }, [model]);
  const retainedModel = model ?? lastModel;
  const ledger = baseModel?.hybrid ?? model?.hybrid;
  const stages: HybridStageControls | undefined = availableModels ? {
    requested: selectedStage, stage, models: availableModels,
    fallback: !!selectedStage && (selectedStage !== known || !!omitted),
  } : undefined;
  const stageModel = model && availableModels?.find((item) => item.stage === model.model_stage);
  const referenceState = useRunReference(run.id, run.status === "completed");
  const baseReference = referenceState.state.status === "loaded" ? referenceState.state.data : undefined;
  const reference = baseReference?.status === "ready" && baseReference.reference?.sequence === run.snapshot.sequence
    ? baseReference.reference : undefined;
  const { resource: stageReference, retry: retryStageReference } = useResource<RunReferenceView>(
    reference && stage !== "backbone" ? resourcePath(apiRoutes.getRunReference.path, "run_id", run.id) + "?stage=" + stage : null,
  );
  const comparison = stage === "backbone" ? (baseReference?.comparison ?? null)
    : stageReference.status === "ready" ? (stageReference.data.comparison ?? null)
    : stageReference.status === "error" ? null : undefined;
  const referenceResults = reference ? <ReferenceResults reference={reference} comparison={comparison}
    foldPending={run.status === "queued" || run.status === "running"}
    retryComparison={stage !== "backbone" && stageReference.status === "error" ? retryStageReference : undefined} />
    : <ReferenceModelStatus {...referenceState} />;
  const [views, setViews] = useState(() => savedDisplay.get(run.id) ?? {
    proteinlab: defaultDisplay, reference: { ...defaultDisplay, coloring: "plddt" as const },
  });
  const [panel, setPanel] = useState<Panel>();
  const mobileButtons = useRef<HTMLDivElement>(null);
  const backRequest = useRef<HTMLAnchorElement>(null);
  const molecule = useRef<RunMoleculeHandle>(null);
  const showReference = !!reference && view !== "proteinlab";
  const showProteinLab = !showReference || (!!model && view === "both");
  const modelVisible = showReference || !!model;
  const referenceView = showReference && !showProteinLab;
  const activeDisplay = referenceView ? "reference" : "proteinlab";
  const layers: WorkspaceLayer[] = showProteinLab ? (showReference ? ["proteinlab", "reference"] : ["proteinlab"]) : ["reference"];

  function changeDisplay(next: DisplayOptions) {
    const updated = { ...views, [activeDisplay]: next };
    setViews(updated);
    savedDisplay.delete(run.id);
    savedDisplay.set(run.id, updated);
    if (savedDisplay.size > displayCacheLimit) {
      const oldest = savedDisplay.keys().next().value;
      if (oldest) savedDisplay.delete(oldest);
    }
  }

  function closePanel() {
    mobileButtons.current?.querySelector<HTMLButtonElement>("[aria-expanded='true']")?.focus();
    setPanel(undefined);
  }

  return (
    <div className="workspace workspace--run" data-panel={panel} onKeyDown={(event) => {
      if (event.key === "Escape" && panel && !event.defaultPrevented &&
        event.target instanceof Element && event.target.closest(".workspace-controls, .workspace-results, .workspace-mobile")) {
        closePanel();
      }
    }}>
      <div className="workspace-mobile glass" ref={mobileButtons}>
        <a href="/workspace" className="text-action" onClick={(event) => {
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
            refreshRun={retryRun} display={views[activeDisplay]} setDisplay={changeDisplay}
            hasModel={modelVisible} molecule={molecule} stages={stages} stageModel={stageModel}
            reportStage={model ? model.model_stage ?? "backbone" : undefined}
            showProteinLab={showProteinLab} referenceView={referenceView} reference={showReference ? reference : undefined}
            selectStage={(nextStage) => navigate(workspaceModelPath(run.id, view, nextStage))} />
        ) : (
          <>
            <Back navigate={navigate} />
            <h1 tabIndex={-1}>Workspace</h1>
            {entry.status === "error" && <button type="button" className="text-action" onClick={retryEntry}>Retry entry</button>}
          </>
        )}
      </aside>
      <main className="workspace-model" aria-label="Model">
        {(retainedModel || showReference) && (
          <div className="workspace-active-model" aria-hidden={!modelVisible} inert={!modelVisible}>
            <RunMolecule runId={run.id} analysis={retainedModel} ref={molecule} selectedBackbone={isCasp(run.snapshot.algorithm_id)}
              reference={reference} comparison={comparison} layers={layers}
              referenceRepresentation={views.reference.representation} referenceColoring={views.reference.coloring}
              referenceSelectionMode={views.reference.selectionMode}
              representation={views.proteinlab.representation}
              coloring={views.proteinlab.coloring === "plddt" ? "element" : views.proteinlab.coloring}
              selectionMode={views.proteinlab.selectionMode}
              showHydrogenBonds={views.proteinlab.showHydrogenBonds} showDisulfideBonds={views.proteinlab.showDisulfideBonds} />
          </div>
        )}
        {!modelVisible && (
          <>
            <div className="workspace-sequence glass" tabIndex={0} aria-label="Run sequence" role="region">
              {run.snapshot.sequence}
            </div>
            <div className="workspace-message">
              {run.status === "completed" && analysis.status === "loading" &&
                <p role="status">{hybrid ? "Folding complete. Loading model…" : "Loading saved backbone…"}</p>}
              {run.status === "completed" && analysis.status === "error" && (
                <>
                  <p role="alert">{analysis.responseStatus === 410 ? "Saved structure is missing or corrupted." : "Saved structure unavailable."}</p>
                  <button type="button" className="text-action" onClick={retryAnalysis}>Retry structure</button>
                </>
              )}
              {run.status === "queued" && <p role="status">Waiting for the folding worker…</p>}
              {run.status === "running" && <p role="status">
                {foldingStages[run.progress?.stage ?? ""] ?? "Folding…"}
              </p>}
              {run.status === "failed" && <p role="alert">Folding could not finish. Try a new run.</p>}
              {run.status === "cancelled" && <p role="status">Run cancelled.</p>}
            </div>
          </>
        )}
      </main>
      <aside className="workspace-results glass" id="workspace-results" aria-label="Results"
        data-expanded={panel === "results"}>
        <div className="workspace-results-body">
          {error && <div className="workspace-actions">
            <p role="alert">Run status unavailable.</p>
            <button type="button" className="text-action" onClick={retryRun}>Retry status</button>
          </div>}
          <WorkspaceResults run={run} analysis={model} hybrid={ledger} comparisonContent={referenceResults}
            referenceSelected={view !== "proteinlab"} />
        </div>
        <div className="workspace-model-toggle" role="group" aria-label="Structure layers">
          <button type="button" className="text-action" aria-pressed={showProteinLab} disabled={showProteinLab && !showReference}
            onClick={() => navigate(workspaceModelPath(run.id, !model ? "proteinlab" : showProteinLab ? "reference" : "both", selectedStage))}>
            {showProteinLab && <Check size={14} aria-hidden="true" />} ProteinLab
          </button>
          <button type="button" className="text-action" aria-label="AI Reference" aria-pressed={showReference}
            title={reference?.model ?? "AI Reference"} disabled={!reference || referenceView}
            onClick={() => navigate(workspaceModelPath(run.id, showReference ? "proteinlab" : "both", selectedStage))}>
            {showReference && <Check size={14} aria-hidden="true" />} AI Reference
          </button>
        </div>
      </aside>
    </div>
  );
}

function RunWorkspace({ runId, selectedStage, view, navigate, onTitleSaved }: {
  runId: string;
  selectedStage: string | null;
  view: WorkspaceViewMode;
  navigate: Navigate;
  onTitleSaved: (entry: EntryView) => void;
}) {
  const { run, error, retry } = useRunStatus(runId);
  if (run) return <WorkspaceView run={run} selectedStage={selectedStage} view={view}
    navigate={navigate} error={error} retryRun={retry} onTitleSaved={onTitleSaved} />;
  return (
    <Placeholder navigate={navigate}>
      {!error ? <p className="muted" role="status">Loading run…</p>
        : error === "missing" ? <p role="status">Run not found.</p>
        : <><p role="alert">Run unavailable.</p><button className="text-action" onClick={retry}>Retry</button></>}
    </Placeholder>
  );
}

export function Workspace({ runId, selectedStage, view, navigate, onTitleSaved }: {
  runId?: string;
  selectedStage: string | null;
  view: WorkspaceViewMode;
  navigate: Navigate;
  onTitleSaved: (entry: EntryView) => void;
}) {
  if (runId) return <RunWorkspace key={runId} runId={runId} selectedStage={selectedStage} view={view}
    navigate={navigate} onTitleSaved={onTitleSaved} />;
  return <Placeholder navigate={navigate}><p className="muted">No run selected.</p></Placeholder>;
}
