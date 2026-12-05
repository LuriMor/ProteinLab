import { useResource } from "../api";
import { apiRoutes } from "../api.generated";
import type { AlgorithmView, EntrySource } from "../api.generated";
import { Library } from "./Library";
import { MolecularPreview } from "./MolecularPreview";
import { Help, ModalAction } from "./primitives";
import type { Navigate } from "./primitives";

export type Draft = { title: string; sequence: string; algorithm: string };

export function Composer({
  draft,
  setDraft,
  library,
  setLibrary,
  navigate,
}: {
  draft: Draft;
  setDraft: (draft: Draft) => void;
  library: EntrySource;
  setLibrary: (source: EntrySource) => void;
  navigate: Navigate;
}) {
  const { resource: catalogue, retry } = useResource<AlgorithmView[]>(apiRoutes.listAlgorithms.path);
  const algorithms = catalogue.status === "ready" ? catalogue.data : [];
  const selected = algorithms.some((algorithm) => algorithm.id === draft.algorithm && algorithm.available)
    ? draft.algorithm : "";

  return (
    <div className="composer-shell">
      <header className="app-header">
        <h1 tabIndex={-1}>ProteinLab</h1>
      </header>
      <div className="composer-layout">
        <Library source={library} setSource={setLibrary} navigate={navigate} />
        <main className="composer">
          <div className="composer-toolbar">
            <label className="name-field">
              <span className="field-label">Name</span>
              <input
                name="name"
                className="line-input"
                value={draft.title}
                placeholder="Untitled protein"
                onChange={(event) => setDraft({ ...draft, title: event.target.value })}
              />
            </label>
            <div className="algorithm-field">
              <div className="field-heading">
                <label className="field-label" htmlFor="algorithm">Algorithm</label>
                <Help label="About algorithm availability">Only available algorithms can start a fold.</Help>
              </div>
              <select
                id="algorithm"
                className="line-input"
                aria-describedby="algorithm-status"
                value={selected}
                onChange={(event) => setDraft({ ...draft, algorithm: event.target.value })}
              >
                <option value="" disabled>Select an algorithm</option>
                {algorithms.map((algorithm) => (
                  <option key={algorithm.id} value={algorithm.id} disabled={!algorithm.available}>
                    {algorithm.name}{algorithm.available ? "" : " (unavailable)"}
                  </option>
                ))}
              </select>
            </div>
            <div className="composer-actions">
              <ModalAction title="Advanced" description="No parameters available." />
              <button type="button" className="text-action fold-action" disabled aria-describedby="algorithm-status">
                Fold it
              </button>
            </div>
          </div>
          <div className="catalogue-status">
            <p id="algorithm-status" className="muted" role="status">
              {catalogue.status === "loading" && "Loading algorithms…"}
              {catalogue.status === "error" && "Algorithm catalogue unavailable."}
              {catalogue.status === "ready" && (
                algorithms.some((algorithm) => algorithm.available)
                  ? "Fold submission unavailable."
                  : "No folding algorithms available."
              )}
            </p>
            {catalogue.status === "error" && <button type="button" className="text-action" onClick={retry}>Retry</button>}
          </div>
          <label className="sequence-field">
            <span className="field-label">Sequence</span>
            <textarea
              name="sequence"
              value={draft.sequence}
              placeholder="Type or paste a sequence"
              spellCheck={false}
              autoCapitalize="characters"
              onChange={(event) => setDraft({ ...draft, sequence: event.target.value })}
            />
          </label>
          <MolecularPreview sequence={draft.sequence} />
        </main>
      </div>
    </div>
  );
}
