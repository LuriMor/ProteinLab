import { useRef, useState } from "react";
import { sendJson, useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type {
  AlgorithmView, ChemistryCatalogueView, EntrySource, EntryView, SubmissionView, SubmitRun,
} from "../api.generated";
import type { useComposerDraft } from "../draft";
import { retainCompatibleParameters } from "../parameters";
import { draftSequenceLimit, plainSequence } from "../sequence";
import { AdvancedParameters } from "./AdvancedParameters";
import { Library } from "./Library";
import { SequenceEditor } from "./SequenceEditor";
import { Help } from "./primitives";
import type { Navigate } from "./primitives";

export function Composer({ draftState, library, setLibrary, navigate }: {
  draftState: ReturnType<typeof useComposerDraft>;
  library: EntrySource;
  setLibrary: (source: EntrySource) => void;
  navigate: Navigate;
}) {
  const { draft, edit, status, flush, id, open, saved, startNew } = draftState;
  const { resource: catalogue, retry } = useResource<AlgorithmView[]>(apiRoutes.listAlgorithms.path);
  const { resource: chemistry, retry: retryChemistry } =
    useResource<ChemistryCatalogueView>(apiRoutes.listResidueChemistry.path);
  const algorithms = catalogue.status === "ready" ? catalogue.data : [];
  const available = algorithms.filter((algorithm) =>
    algorithm.available && algorithm.versions.some((version) => version.available && version.enabled));
  const selected = available.find((algorithm) => algorithm.id === draft.algorithm);
  const version = selected?.versions.find((candidate) => candidate.available && candidate.enabled);
  const sequence = plainSequence(draft.sequence);
  const submissionLimit = selected?.max_submission_sequence_length;
  const exceedsLimit = submissionLimit != null && (sequence?.length ?? 0) > submissionLimit;
  const activeRequest = useRef(false);
  const [submitting, setSubmitting] = useState(false);
  const [submissionError, setSubmissionError] = useState("");
  const [parameterNotice, setParameterNotice] = useState("");

  async function submit(example?: EntryView) {
    if (!selected || !version || activeRequest.current || (!example && !sequence)) return;
    if (submissionLimit != null && (example?.sequence_length ?? sequence?.length ?? 0) > submissionLimit) return;
    activeRequest.current = true;
    setSubmitting(true);
    setSubmissionError("");

    try {
      if (!await flush() && (!example || status !== "invalid")) return;
      const entryId = example?.id ?? id();
      if (!entryId) return;
      const request: SubmitRun = {
        entry_id: entryId,
        algorithm_id: selected.id,
        implementation_version: version.version,
        parameters: draft.parameters,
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

  const cannotFold = !selected || !sequence || exceedsLimit || draft.sequence.length > draftSequenceLimit ||
    status === "restoring" || submitting;

  return (
    <div className="composer-shell">
      <header className="app-header">
        <h1 tabIndex={-1}>ProteinLab</h1>
        {id() && <button type="button" className="text-action" disabled={submitting}
          onClick={() => void startNew()}>New draft</button>}
      </header>
      <div className="composer-layout">
        <Library source={library} setSource={setLibrary} navigate={navigate}
          onExample={(entry) => void submit(entry)} canLaunchExample={!!selected && !submitting}
          exampleSequenceLimit={submissionLimit}
          onOpenDraft={(entry) => { if (!submitting) void open(entry); }} savedRevision={saved} />
        <main className="composer">
          <fieldset className="composer-fields" disabled={submitting} aria-label="Protein composer">
            <div className="composer-toolbar">
              <label className="name-field">
                <span className="field-label">Name</span>
                <input name="name" className="line-input" value={draft.title}
                  placeholder="Untitled protein" maxLength={200}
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
                    edit({ ...draft, algorithm, parameters: retained });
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
                <AdvancedParameters version={version} parameters={draft.parameters}
                  onChange={(parameters) => edit({ ...draft, parameters })} />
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
                {exceedsLimit && `New folds support up to ${submissionLimit} residues.`}
              </p>
              {catalogue.status === "error" && <button type="button" className="text-action" onClick={retry}>Retry</button>}
            </div>
            {submissionError && <p className="sequence-feedback" role="alert">{submissionError}</p>}
            {parameterNotice && <p className="draft-status muted" role="status">{parameterNotice}</p>}
            {status !== "idle" && (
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
            <SequenceEditor value={draft.sequence} onChange={(value) => edit({ ...draft, sequence: value })}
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
    </div>
  );
}
