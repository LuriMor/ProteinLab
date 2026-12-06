import { useEffect, useEffectEvent, useId, useImperativeHandle, useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent, Ref } from "react";
import type { ReferenceComparisonView, ReferenceModelView, RunAnalysisView, RunResidueView } from "../api.generated";
import type { ReferenceColoring, WorkspaceCamera, WorkspaceColoring, WorkspaceDisplayFacts, WorkspaceModel,
  WorkspaceLayer, WorkspacePick, WorkspaceRepresentation, WorkspaceResidue, WorkspaceViewer } from "./workspace-molstar";
import "./RunMolecule.css";

export type { ReferenceColoring, WorkspaceColoring, WorkspaceLayer, WorkspaceRepresentation } from "./workspace-molstar";
export type WorkspaceSelectionMode = "residue" | "range";
export type RunMoleculeHandle = { fit(): void; clearSelection(): void };

type Point = { x: number; y: number };
type Selection = { layer: WorkspaceLayer; start: number; end: number; awaitingEnd: boolean };
type DetailAnchor = { point?: Point; atomName?: string };
type SavedView = { artifactId?: string; selection: Selection | null; camera?: WorkspaceCamera };

const savedViews = new Map<string, SavedView>();
const viewCacheLimit = 16;
const detailVisual = { representation: "ball-and-stick", coloring: "element" } as const;

export function useWorkspaceViewer(onPick?: (pick: WorkspacePick | null) => void, onDispose?: (viewer: WorkspaceViewer) => void,
  enabled = true) {
  const host = useRef<HTMLDivElement>(null);
  const element = useRef<HTMLCanvasElement>(null);
  const [viewer, setViewer] = useState<WorkspaceViewer>();
  const [initializationFailed, setInitializationFailed] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const handlePick = useEffectEvent((pick: WorkspacePick | null) => onPick?.(pick));
  const handleDispose = useEffectEvent((instance: WorkspaceViewer) => onDispose?.(instance));

  useEffect(() => {
    if (!enabled || !host.current || !element.current) return;
    const parent = host.current;
    const target = element.current;
    const controller = new AbortController();
    let instance: WorkspaceViewer | undefined;

    async function initialize() {
      try {
        const { createWorkspaceViewer } = await import("./workspace-molstar");
        controller.signal.throwIfAborted();
        instance = await createWorkspaceViewer(parent, target, setContextLost, controller.signal, onPick ? handlePick : undefined);
        if (controller.signal.aborted) instance.dispose();
        else setViewer(instance);
      } catch {
        if (!controller.signal.aborted) setInitializationFailed(true);
      }
    }

    void initialize();
    return () => {
      controller.abort();
      if (instance) {
        handleDispose(instance);
        instance.dispose();
      }
    };
  }, [enabled]);

  return { host, element, viewer, unavailable: initializationFailed || contextLost };
}

function BondedResidue({ source, residue, artifactId, atomLabel }: {
  source: WorkspaceModel; residue: WorkspaceResidue; artifactId: string; atomLabel: string;
}) {
  const { host, element, viewer, unavailable } = useWorkspaceViewer();
  const [model, setModel] = useState<{ index: number; artifactId: string; ready: boolean }>();
  const current = model?.index === residue.index && model.artifactId === artifactId ? model : undefined;
  const ready = !!current?.ready && !unavailable;

  const load = useEffectEvent((instance: WorkspaceViewer, signal: AbortSignal) =>
    instance.load(source, detailVisual, signal, { onlyResidue: residue.index }));
  useEffect(() => {
    if (!viewer) return;
    const controller = new AbortController();
    const position = { index: residue.index, artifactId };
    void load(viewer, controller.signal).then(
      () => { if (!controller.signal.aborted) setModel({ ...position, ready: true }); },
      () => { if (!controller.signal.aborted) setModel({ ...position, ready: false }); },
    );
    return () => controller.abort();
  }, [artifactId, residue.index, viewer]);

  return (
    <div className="run-residue-viewport">
      <div className="run-canvas-host" ref={host} aria-hidden={!ready}>
        <canvas ref={element} role="img" aria-label={`Saved ${residue.component_id} ${residue.number} ${atomLabel}`} />
      </div>
      {!ready && (
        <p className="run-molecule-state muted" role="status">
          {unavailable || current?.ready === false ? "Residue view unavailable." : "Loading residue…"}
        </p>
      )}
    </div>
  );
}

function angle(value: number | null) {
  return value == null ? "—" : `${value.toFixed(1)}°`;
}

function BackboneFacts({ analysis, residue, secondary }: { analysis: RunAnalysisView; residue: RunResidueView; secondary?: string }) {
  const contacts = analysis.contacts.filter((item) => item.first_index === residue.index || item.second_index === residue.index).length;
  const hydrogenBonds = analysis.hydrogen_bonds?.filter((item) => item.donor_index === residue.index || item.acceptor_index === residue.index).length;
  const atomic = analysis.hybrid?.atomic;
  const packing = analysis.model_stage === "reconstructed" ? atomic?.reconstructed :
    analysis.model_stage === "refined" ? atomic?.refined : undefined;
  const rotamer = packing?.audit?.rotamer_observations.find((item) => item.residue_index === residue.index);
  return (
    <dl className="run-residue-facts">
      <div><dt>φ</dt><dd>{angle(residue.phi_deg)}</dd></div>
      <div><dt>ψ</dt><dd>{angle(residue.psi_deg)}</dd></div>
      <div><dt>Incoming ω</dt><dd>{angle(residue.omega_deg)}</dd></div>
      {secondary && <div><dt>Secondary structure</dt><dd>{secondary}</dd></div>}
      {rotamer && <div><dt>Side-chain χ ({rotamer.name})</dt><dd>{rotamer.chi_degrees.map(angle).join(", ")}</dd></div>}
      <div><dt>Cα contacts</dt><dd>{contacts}</dd></div>
      {hydrogenBonds != null && <div><dt>Backbone H-bond proxies</dt><dd>{hydrogenBonds}</dd></div>}
      {residue.ramachandran && <div><dt>Ramachandran</dt><dd>{residue.ramachandran.region}</dd></div>}
      {residue.exposure_angstrom2 != null && <div><dt>Backbone exposure</dt><dd>{residue.exposure_angstrom2.toFixed(1)} Å²</dd></div>}
    </dl>
  );
}

function ViewerLegend({ facts, showSecondary, showSecondaryColors, showHydrogenBonds, showDisulfideBonds,
  confidence, comparison, referenceTint }: {
  facts: WorkspaceDisplayFacts;
  showSecondary: boolean;
  showSecondaryColors: boolean;
  showHydrogenBonds: boolean;
  showDisulfideBonds: boolean;
  confidence: boolean;
  comparison?: "aligned" | "unavailable";
  referenceTint: boolean;
}) {
  if (!showSecondary && !showHydrogenBonds && !showDisulfideBonds && !confidence && !comparison) return null;
  const labels = { helix: "Helix", sheet: "Strand/bridge", turn: "Turn/bend", coil: "Coil" } as const;
  return (
    <div className="run-viewer-legend glass" role="status">
      {comparison && <p>{comparison === "aligned" ? "Cα superposition" : "Superposition unavailable"}
        {referenceTint && " · AI reference in blue"}</p>}
      {showSecondary && <p>Mol* DSSP</p>}
      {showSecondaryColors && (
        <ul aria-label="Secondary structure colors">
          {(Object.keys(labels) as Array<keyof typeof labels>).map((key) => (
            <li key={key}><span aria-hidden="true" style={{ backgroundColor: `#${facts.colors[key].toString(16).padStart(6, "0")}` }} />{labels[key]}</li>
          ))}
        </ul>
      )}
      {showHydrogenBonds && <p>{facts.hydrogenBonds == null ? "Backbone H-bond proxies unavailable" :
        `${facts.hydrogenBonds} backbone H-bond ${facts.hydrogenBonds === 1 ? "proxy" : "proxies"} · Virtual H`}</p>}
      {showDisulfideBonds && <p>{facts.disulfideBonds == null ? "Disulfides unavailable in backbone view" :
        `${facts.disulfideBonds} declared disulfide ${facts.disulfideBonds === 1 ? "bond" : "bonds"}`}</p>}
      {confidence && <div aria-label="Provider pLDDT colors"><p>Provider pLDDT</p>
        <ul><li><span style={{ backgroundColor: "#ff7d45" }} />≤50</li><li><span style={{ backgroundColor: "#ffdb13" }} />&gt;50–70</li>
          <li><span style={{ backgroundColor: "#65cbf3" }} />&gt;70–90</li><li><span style={{ backgroundColor: "#0053d6" }} />&gt;90</li></ul>
      </div>}
    </div>
  );
}

function residueName(residue: WorkspaceResidue) {
  return `${residue.component_id} ${residue.number}${residue.insertion_code ?? ""}`;
}

function screenPoint(element: HTMLElement): Point {
  const bounds = element.getBoundingClientRect();
  return { x: bounds.left + bounds.width / 2, y: bounds.bottom };
}

type DisplayProps = {
  representation?: WorkspaceRepresentation;
  selectionMode?: WorkspaceSelectionMode;
  showHydrogenBonds?: boolean;
  showDisulfideBonds?: boolean;
  ref?: Ref<RunMoleculeHandle>;
};

export function RunMolecule({ runId, analysis, reference, comparison, selectedBackbone, ...props }: DisplayProps & {
  runId: string;
  analysis?: RunAnalysisView;
  coloring?: WorkspaceColoring;
  reference?: ReferenceModelView;
  comparison?: ReferenceComparisonView | null;
  selectedBackbone?: boolean;
  layers?: readonly WorkspaceLayer[];
  referenceRepresentation?: WorkspaceRepresentation;
  referenceColoring?: ReferenceColoring;
  referenceSelectionMode?: WorkspaceSelectionMode;
}) {
  const source: WorkspaceModel | undefined = analysis && {
    sequence: analysis.sequence, representation: analysis.representation, format: analysis.format,
    structureText: analysis.pdb, residues: analysis.residues, atomicBonds: analysis.atomic_bonds,
    hydrogenBonds: analysis.hydrogen_bonds,
  };
  const modelLabel = analysis?.representation === "heavy_atom" ?
    `${analysis.model_stage === "refined" ? "refined" : "reconstructed"} heavy atoms` :
    analysis?.model_stage === "initial" ? "initial backbone" : analysis?.model_stage === "ga" ? "GA backbone" :
    analysis?.model_stage === "remc" ? "REMC backbone" : selectedBackbone ? "selected backbone" : "best-scored backbone";
  const stage = analysis?.model_stage ?? "backbone";
  const stageModel = analysis?.hybrid?.models.find((item) => item.stage === stage);
  const comparisonArtifact = stageModel?.mmcif ?? stageModel?.pdb;
  const sameStage = analysis && comparison?.stage === stage &&
    comparison.model_structure_sha256 === (comparisonArtifact?.sha256 ?? analysis.source.analysis_sha256) &&
    comparison.model_coordinate_format === (comparisonArtifact?.format ?? analysis.source.analysis_coordinate_format);
  const superposition = sameStage ? comparison?.superposition : undefined;
  const referenceSource: WorkspaceModel | undefined = reference && {
    structureText: reference.structure_text, sequence: reference.sequence, format: reference.format,
    representation: "reference", residues: reference.residues.map((residue) => ({ ...residue, chain_id: reference.chain_id })),
    atomicBonds: reference.atomic_bonds, confidence: reference.ca_plddt, superposition,
  };
  return <WorkspaceMolecule {...props} source={source} referenceSource={referenceSource} analysis={analysis} modelLabel={modelLabel}
    modelKey={runId} artifactId={analysis?.source.structure_artifact_id}
    referenceArtifactId={reference ? `${reference.structure_sha256}/${superposition ? comparison?.model_structure_sha256 : "original"}` : undefined} />;
}

function WorkspaceMolecule({ source, analysis, modelKey, artifactId, modelLabel, representation = "ball-and-stick",
  coloring = "element", selectionMode = "residue", showHydrogenBonds = false, showDisulfideBonds = false,
  referenceSource, referenceArtifactId, referenceRepresentation = "ball-and-stick", referenceColoring = "element",
  referenceSelectionMode = "residue", layers = ["proteinlab"], ref }: DisplayProps & {
  source?: WorkspaceModel;
  analysis?: RunAnalysisView;
  modelKey: string;
  artifactId?: string;
  modelLabel: string;
  coloring?: WorkspaceColoring;
  referenceSource?: WorkspaceModel;
  referenceArtifactId?: string;
  referenceRepresentation?: WorkspaceRepresentation;
  referenceColoring?: ReferenceColoring;
  referenceSelectionMode?: WorkspaceSelectionMode;
  layers?: readonly WorkspaceLayer[];
}) {
  const detailRegion = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const panel = useRef<HTMLElement>(null);
  const focusReturn = useRef<HTMLElement | null>(null);
  const label = useId();
  const cached = savedViews.get(modelKey);
  const [storedSelection, setSelection] = useState<Selection | null>(() => cached?.selection ?? null);
  const showReference = !!referenceSource && layers.includes("reference");
  const showProteinLab = !!source && (layers.includes("proteinlab") || !showReference);
  const selection = storedSelection && (storedSelection.layer === "reference" ? showReference : showProteinLab) ? storedSelection : null;
  const selectedLayer = selection?.layer ?? (showProteinLab ? "proteinlab" : "reference");
  const reference = selectedLayer === "reference";
  const selectedSource = reference && referenceSource ? referenceSource : source;
  const heavy = selectedSource?.representation === "heavy_atom";
  const atomLabel = reference ? "reference atoms" : heavy ? "heavy atoms" : "backbone atoms";
  const both = showReference && showProteinLab;
  const canvasLabel = both ? "ProteinLab and AI reference" : showReference ? "AI reference" : modelLabel;
  const scene = `${showProteinLab ? artifactId : ""}/${showReference ? referenceArtifactId : ""}`;
  const [selectedAtomCount, setSelectedAtomCount] = useState(0);
  const [selectedDetail, setDetail] = useState<DetailAnchor & { artifactId: string }>();
  const detail = selectedDetail?.artifactId === scene ? selectedDetail : undefined;
  const cameraArtifactId = artifactId ?? referenceArtifactId;
  const [loaded, setLoaded] = useState<{ artifactId?: string; scene: string; ready: boolean;
    facts?: Partial<Record<WorkspaceLayer, WorkspaceDisplayFacts>> }>();
  const [displayFailed, setDisplayFailed] = useState(false);
  const { host, element, viewer, unavailable } = useWorkspaceViewer(
    (pick) => {
      if (pick) choose(pick.layer, pick.index, pick.extend, { point: pick.point, atomName: pick.atomName }, element.current);
      else clearSelection();
    },
    (instance) => {
      const camera = loaded?.scene === scene && loaded.ready ? instance.camera() : undefined;
      savedViews.delete(modelKey);
      savedViews.set(modelKey, { artifactId: cameraArtifactId, selection, camera });
      if (savedViews.size > viewCacheLimit) {
        const oldest = savedViews.keys().next().value;
        if (oldest) savedViews.delete(oldest);
      }
    },
  );
  const model = loaded?.scene === scene ? loaded : undefined;
  const ready = !!model?.ready && !unavailable;

  function clearSelection() {
    setSelection(null);
    setDetail(undefined);
  }

  function closeDetail() {
    setDetail(undefined);
    focusReturn.current?.focus({ preventScroll: true });
  }

  function choose(layer: WorkspaceLayer, index: number, extend: boolean, anchor: DetailAnchor, origin: HTMLElement | null) {
    const model = layer === "reference" ? referenceSource : source;
    if (!ready || !model?.residues[index]) return;
    const mode = layer === "reference" ? referenceSelectionMode : selectionMode;
    if (selection?.layer === layer && (extend || (mode === "range" && selection.awaitingEnd))) {
      setSelection({ layer, start: selection.start, end: index, awaitingEnd: false });
    } else {
      setSelection({ layer, start: index, end: index, awaitingEnd: mode === "range" });
    }
    focusReturn.current = origin;
    setDetail({ ...anchor, artifactId: scene });
  }

  useImperativeHandle(ref, () => ({ fit: () => viewer?.fit(), clearSelection }), [viewer]);

  const load = useEffectEvent((instance: WorkspaceViewer, signal: AbortSignal) =>
    instance.loadScene([
      ...(showProteinLab && source ? [{ layer: "proteinlab" as const, model: source,
        visual: { representation, coloring, showHydrogenBonds, showDisulfideBonds } }] : []),
      ...(showReference && referenceSource ? [{ layer: "reference" as const, model: referenceSource,
        visual: { representation: referenceRepresentation, coloring: referenceColoring } }] : []),
    ], signal, { camera: loaded && loaded.artifactId === cameraArtifactId ? instance.camera() :
      cached && cached.artifactId === cameraArtifactId ? cached.camera : undefined }));
  useEffect(() => {
    if (!viewer) return;
    const controller = new AbortController();
    setDetail(undefined);
    void load(viewer, controller.signal).then(
      () => { if (!controller.signal.aborted) setLoaded({ artifactId: cameraArtifactId, scene, ready: true,
        facts: { proteinlab: viewer.facts("proteinlab"), reference: viewer.facts("reference") } }); },
      () => { if (!controller.signal.aborted) setLoaded({ artifactId: cameraArtifactId, scene, ready: false }); },
    );
    return () => controller.abort();
  }, [cameraArtifactId, scene, viewer]);

  useEffect(() => {
    if (!ready || !viewer) return;
    const controller = new AbortController();
    setDisplayFailed(false);
    void Promise.all([
      viewer.updateVisual({ representation, coloring, showHydrogenBonds, showDisulfideBonds }, controller.signal, "proteinlab"),
      viewer.updateVisual({ representation: referenceRepresentation, coloring: referenceColoring }, controller.signal, "reference"),
    ]).catch(() => {
      if (!controller.signal.aborted) setDisplayFailed(true);
    });
    return () => controller.abort();
  }, [ready, viewer, representation, coloring, showHydrogenBonds, showDisulfideBonds, referenceRepresentation, referenceColoring]);

  useEffect(() => {
    if (ready && viewer) setSelectedAtomCount(viewer.select(selection?.start ?? null, selection?.end ?? null, selection?.layer));
    const scroller = strip.current;
    const active = selection && scroller?.children[selection.end];
    if (!scroller || !(active instanceof HTMLElement)) return;
    if (active.offsetLeft < scroller.scrollLeft) scroller.scrollLeft = active.offsetLeft;
    const right = active.offsetLeft + active.offsetWidth;
    if (right > scroller.scrollLeft + scroller.clientWidth) scroller.scrollLeft = right - scroller.clientWidth;
  }, [ready, selection, viewer]);

  useEffect(() => {
    if (!ready || !detail) return;
    function dismiss(event: globalThis.KeyboardEvent) {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector("dialog[open]") ||
          detailRegion.current?.closest("[inert]")) return;
      event.preventDefault();
      closeDetail();
    }
    window.addEventListener("keydown", dismiss);
    return () => window.removeEventListener("keydown", dismiss);
  }, [detail, ready]);

  useLayoutEffect(() => {
    const frame = detailRegion.current;
    const popover = panel.current;
    if (!detail || !frame || !popover) return;
    const scrollRegion = strip.current;
    const gap = 12;
    function place() {
      if (!frame || !popover || !detail) return;
      const bounds = frame.getBoundingClientRect();
      const currentTrigger = focusReturn.current;
      const fallback = { x: bounds.left + bounds.width / 2, y: bounds.top + bounds.height / 2 };
      const anchor = currentTrigger && scrollRegion?.contains(currentTrigger)
        ? screenPoint(currentTrigger) : detail.point ?? fallback;
      const floor = (scrollRegion?.getBoundingClientRect().bottom ?? bounds.top) - bounds.top + gap;
      const x = anchor.x - bounds.left;
      const y = anchor.y - bounds.top;
      const width = popover.offsetWidth;
      const preferredLeft = x < bounds.width / 2 ? x - width - gap : x + gap;
      const left = Math.max(gap, Math.min(preferredLeft, bounds.width - width - gap));
      const crossesPick = x >= left - gap && x <= left + width + gap;
      const bottomStart = Math.max(floor, y + gap);
      const below = bounds.height - bottomStart - gap;
      const above = y - gap - floor;
      const useBelow = below >= Math.min(popover.scrollHeight, above);
      // If the panel cannot stay beside the pick, retain a gap above or below it.
      const space = useBelow ? below : above;
      popover.style.maxHeight = crossesPick && space > 96 ? `${space}px` : "";
      const height = popover.offsetHeight;
      const top = useBelow ? bottomStart : y - gap - height;
      popover.style.left = `${left}px`;
      popover.style.top = `${Math.max(floor, Math.min(top, bounds.height - height - gap))}px`;
    }
    place();
    const observer = new ResizeObserver(place);
    observer.observe(frame);
    observer.observe(popover);
    scrollRegion?.addEventListener("scroll", place);
    return () => {
      observer.disconnect();
      scrollRegion?.removeEventListener("scroll", place);
    };
  }, [detail, ready]);

  function chooseByKey(event: KeyboardEvent<HTMLButtonElement>, current: number) {
    if (!selectedSource) return;
    const last = selectedSource.residues.length - 1;
    let index: number;
    switch (event.key) {
      case "ArrowLeft": index = Math.max(0, current - 1); break;
      case "ArrowRight": index = Math.min(last, current + 1); break;
      case "Home": index = 0; break;
      case "End": index = last; break;
      default: return;
    }
    const button = strip.current?.children[index];
    if (!(button instanceof HTMLButtonElement)) return;
    event.preventDefault();
    button.focus({ preventScroll: true });
    choose(selectedLayer, index, event.shiftKey, { point: screenPoint(button) }, button);
  }

  const low = selection ? Math.min(selection.start, selection.end) : -1;
  const high = selection ? Math.max(selection.start, selection.end) : -1;
  const first = selectedSource?.residues[low];
  const last = selectedSource?.residues[high];
  const single = first && low === high;
  const localDssp = showProteinLab && (representation === "cartoon" || representation === "cartoon-and-atoms" || coloring === "secondary-structure");
  const referenceDssp = showReference && (referenceRepresentation === "cartoon" || referenceRepresentation === "cartoon-and-atoms" ||
    referenceColoring === "secondary-structure");
  const localFacts = model?.facts?.proteinlab;
  const referenceFacts = model?.facts?.reference;
  const legendFacts = localFacts ?? referenceFacts;
  const selectedSummary = first && last && (single ? `Chain ${first.chain_id} · ${residueName(first)}` :
    `Chain ${first.chain_id} · ${residueName(first)}–${residueName(last)} · ${high - low + 1} residues`);

  return (
    <div className="run-molecule">
      <div className="run-canvas-host" ref={host} aria-hidden={!ready}>
        <canvas ref={element} role="img" aria-label={`3D ${canvasLabel}`} tabIndex={ready ? 0 : -1} />
      </div>
      {!ready && <p className="run-molecule-state muted" role="status">
        {unavailable || model?.ready === false ? `3D ${reference ? "AI reference" : heavy ? "heavy-atom model" : "backbone"} unavailable.` :
          `Loading saved ${reference ? "AI reference" : heavy ? "heavy-atom model" : "backbone"}…`}
      </p>}
      {displayFailed && <p className="run-molecule-state muted" role="status">Display change unavailable.</p>}
      {ready && legendFacts && !displayFailed && <ViewerLegend facts={legendFacts} showSecondary={localDssp || referenceDssp}
        showSecondaryColors={(showProteinLab && coloring === "secondary-structure") || (showReference && referenceColoring === "secondary-structure")}
        showHydrogenBonds={showProteinLab && showHydrogenBonds} showDisulfideBonds={showProteinLab && showDisulfideBonds}
        confidence={showReference && referenceColoring === "plddt" && !!referenceSource?.confidence}
        comparison={both ? referenceSource?.superposition ? "aligned" : "unavailable" : undefined}
        referenceTint={both && referenceColoring === "element"} />}
      <section className="run-molecule-sequence glass" aria-label={reference ? "Reference sequence" : "Run sequence"}>
        <div className="run-sequence-residues" ref={strip} role="group" aria-label={reference ? "Reference residues" : "Saved backbone residues"}>
          {selectedSource?.residues.map((residue) => (
            <button className="text-action run-sequence-residue" type="button" key={residue.index}
              aria-label={`${residueName(residue)} · chain ${residue.chain_id}`}
              aria-pressed={residue.index >= low && residue.index <= high}
              tabIndex={(selection?.end ?? 0) === residue.index ? 0 : -1} disabled={!ready}
              onKeyDown={(event) => chooseByKey(event, residue.index)}
              onClick={(event) => choose(selectedLayer, residue.index, event.shiftKey, { point: screenPoint(event.currentTarget) }, event.currentTarget)}>
              <span aria-hidden="true">{residue.number}{residue.insertion_code}</span>{residue.code}
            </button>
          ))}
        </div>
        <p className="run-selection-status" role="status">{selectedSummary}
          {ready && selectedSummary && selectedAtomCount > 0 && ` · ${selectedAtomCount} atoms selected`}</p>
      </section>
      <div className="run-residue-region" ref={detailRegion}>
        {ready && detail && selectedSource && first && last && (
          <section className="run-residue-detail glass" ref={panel} role="dialog" aria-labelledby={label}>
            <header>
              <h2 id={label}>{single ? residueName(first) : `${residueName(first)}–${residueName(last)}`}</h2>
              <button className="text-action" type="button" aria-label="Close residue detail" onClick={closeDetail}>×</button>
            </header>
            {both && <p className="muted">{reference ? "AI reference" : "ProteinLab"}</p>}
            <p className="muted">Chain {first.chain_id}
              {single && detail.atomName && ` · Picked ${detail.atomName}`}
              {!single && ` · ${high - low + 1} residues`}
            </p>
            {single ? (
              <>
                <p className="muted">{reference ? `${first.atoms.length} reference atoms` : heavy ?
                  `${first.atoms.length} heavy atoms · Hydrogens implicit` : `Bonded backbone · ${first.atoms.length} atoms`}</p>
                <BondedResidue source={selectedSource} residue={first} artifactId={`${scene}/${selectedLayer}`} atomLabel={atomLabel} />
                {!reference && analysis && <BackboneFacts analysis={analysis} residue={analysis.residues[first.index]}
                  secondary={localDssp ? localFacts?.secondary[first.index] : undefined} />}
                {reference && <dl className="run-residue-facts">
                  {referenceDssp && <div><dt>Secondary structure</dt><dd>{referenceFacts?.secondary[first.index]}</dd></div>}
                  {selectedSource.confidence && <div><dt>Provider pLDDT</dt><dd>{selectedSource.confidence[first.index].toFixed(1)}</dd></div>}
                </dl>}
              </>
            ) : <p>{selectedSource.residues.slice(low, high + 1).reduce((total, residue) => total + residue.atoms.length, 0)} {atomLabel}</p>}
          </section>
        )}
      </div>
    </div>
  );
}
