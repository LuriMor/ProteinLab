import { useEffect, useEffectEvent, useId, useImperativeHandle, useLayoutEffect, useRef, useState } from "react";
import type { KeyboardEvent, Ref } from "react";
import type { RunAnalysisView, RunResidueView } from "../api.generated";
import type { WorkspaceCamera, WorkspaceColoring, WorkspacePick, WorkspaceRepresentation, WorkspaceViewer } from "./workspace-molstar";
import "./RunMolecule.css";

export type { WorkspaceColoring, WorkspaceRepresentation } from "./workspace-molstar";
export type WorkspaceSelectionMode = "residue" | "range";
export type RunMoleculeHandle = { fit(): void; clearSelection(): void };

type Point = { x: number; y: number };
type Selection = { start: number; end: number; awaitingEnd: boolean };
type DetailAnchor = { point?: Point; atomName?: string };
type SavedView = { pdb: string; selection: Selection | null; camera?: WorkspaceCamera };

const savedViews = new Map<string, SavedView>();
const viewCacheLimit = 16;
const detailVisual = { representation: "ball-and-stick", coloring: "element" } as const;

function useWorkspaceViewer(onPick?: (pick: WorkspacePick | null) => void, onDispose?: (viewer: WorkspaceViewer) => void) {
  const host = useRef<HTMLDivElement>(null);
  const element = useRef<HTMLCanvasElement>(null);
  const [viewer, setViewer] = useState<WorkspaceViewer>();
  const [initializationFailed, setInitializationFailed] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const handlePick = useEffectEvent((pick: WorkspacePick | null) => onPick?.(pick));
  const handleDispose = useEffectEvent((instance: WorkspaceViewer) => onDispose?.(instance));

  useEffect(() => {
    if (!host.current || !element.current) return;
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
  }, []);

  return { host, element, viewer, unavailable: initializationFailed || contextLost };
}

function BondedResidue({ analysis, residue }: { analysis: RunAnalysisView; residue: RunResidueView }) {
  const { host, element, viewer, unavailable } = useWorkspaceViewer();
  const [model, setModel] = useState<{ index: number; pdb: string; ready: boolean }>();
  const current = model?.index === residue.index && model.pdb === analysis.pdb ? model : undefined;
  const ready = !!current?.ready && !unavailable;

  const load = useEffectEvent((instance: WorkspaceViewer, signal: AbortSignal) =>
    instance.load(analysis, detailVisual, signal, { onlyResidue: residue.index }));
  useEffect(() => {
    if (!viewer) return;
    const controller = new AbortController();
    const position = { index: residue.index, pdb: analysis.pdb };
    void load(viewer, controller.signal).then(
      () => { if (!controller.signal.aborted) setModel({ ...position, ready: true }); },
      () => { if (!controller.signal.aborted) setModel({ ...position, ready: false }); },
    );
    return () => controller.abort();
  }, [analysis.pdb, residue.index, viewer]);

  return (
    <div className="run-residue-viewport">
      <div className="run-canvas-host" ref={host} aria-hidden={!ready}>
        <canvas ref={element} role="img" aria-label={`Saved ${residue.component_id} ${residue.number} backbone atoms`} />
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

function BackboneFacts({ analysis, residue }: { analysis: RunAnalysisView; residue: RunResidueView }) {
  const contacts = analysis.contacts.filter((item) => item.first_index === residue.index || item.second_index === residue.index).length;
  const hydrogenBonds = analysis.hydrogen_bonds?.filter((item) => item.donor_index === residue.index || item.acceptor_index === residue.index).length;
  return (
    <dl className="run-residue-facts">
      <div><dt>φ</dt><dd>{angle(residue.phi_deg)}</dd></div>
      <div><dt>ψ</dt><dd>{angle(residue.psi_deg)}</dd></div>
      <div><dt>Incoming ω</dt><dd>{angle(residue.omega_deg)}</dd></div>
      <div><dt>Cα contacts</dt><dd>{contacts}</dd></div>
      {hydrogenBonds != null && <div><dt>Backbone H-bond proxies</dt><dd>{hydrogenBonds}</dd></div>}
      {residue.ramachandran && <div><dt>Ramachandran</dt><dd>{residue.ramachandran.region}</dd></div>}
      {residue.exposure_angstrom2 != null && <div><dt>Backbone exposure</dt><dd>{residue.exposure_angstrom2.toFixed(1)} Å²</dd></div>}
    </dl>
  );
}

function residueName(residue: RunResidueView) {
  return `${residue.component_id} ${residue.number}`;
}

function screenPoint(element: HTMLElement): Point {
  const bounds = element.getBoundingClientRect();
  return { x: bounds.left + bounds.width / 2, y: bounds.bottom };
}

export function RunMolecule({ analysis, representation = "ball-and-stick", coloring = "element", selectionMode = "residue", ref }: {
  analysis: RunAnalysisView;
  representation?: WorkspaceRepresentation;
  coloring?: WorkspaceColoring;
  selectionMode?: WorkspaceSelectionMode;
  ref?: Ref<RunMoleculeHandle>;
}) {
  const detailRegion = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const panel = useRef<HTMLElement>(null);
  const focusReturn = useRef<HTMLElement | null>(null);
  const label = useId();
  const cached = savedViews.get(analysis.run_id);
  const saved = cached?.pdb === analysis.pdb ? cached : undefined;
  const [selection, setSelection] = useState<Selection | null>(() => saved?.selection ?? null);
  const [detail, setDetail] = useState<DetailAnchor>();
  const [loaded, setLoaded] = useState<{ pdb: string; ready: boolean }>();
  const [displayFailed, setDisplayFailed] = useState(false);
  const { host, element, viewer, unavailable } = useWorkspaceViewer(
    (pick) => {
      if (pick) choose(pick.index, pick.extend, { point: pick.point, atomName: pick.atomName }, element.current);
      else clearSelection();
    },
    (instance) => {
      const camera = instance.camera();
      if (!camera) return;
      savedViews.delete(analysis.run_id);
      savedViews.set(analysis.run_id, { pdb: analysis.pdb, selection, camera });
      if (savedViews.size > viewCacheLimit) {
        const oldest = savedViews.keys().next().value;
        if (oldest) savedViews.delete(oldest);
      }
    },
  );
  const model = loaded?.pdb === analysis.pdb ? loaded : undefined;
  const ready = !!model?.ready && !unavailable;

  function clearSelection() {
    setSelection(null);
    setDetail(undefined);
  }

  function closeDetail() {
    setDetail(undefined);
    focusReturn.current?.focus({ preventScroll: true });
  }

  function choose(index: number, extend: boolean, anchor: DetailAnchor, origin: HTMLElement | null) {
    if (!ready || !analysis.residues[index]) return;
    if (selection && (extend || (selectionMode === "range" && selection.awaitingEnd))) {
      setSelection({ start: selection.start, end: index, awaitingEnd: false });
    } else {
      setSelection({ start: index, end: index, awaitingEnd: selectionMode === "range" });
    }
    focusReturn.current = origin;
    setDetail(anchor);
  }

  useImperativeHandle(ref, () => ({ fit: () => viewer?.fit(), clearSelection }), [viewer]);

  const load = useEffectEvent((instance: WorkspaceViewer, signal: AbortSignal) =>
    instance.load(analysis, { representation, coloring }, signal, { camera: saved?.camera }));
  useEffect(() => {
    if (!viewer) return;
    const controller = new AbortController();
    const pdb = analysis.pdb;
    void load(viewer, controller.signal).then(
      () => { if (!controller.signal.aborted) setLoaded({ pdb, ready: true }); },
      () => { if (!controller.signal.aborted) setLoaded({ pdb, ready: false }); },
    );
    return () => controller.abort();
  }, [analysis.pdb, viewer]);

  useEffect(() => {
    if (!ready || !viewer) return;
    const controller = new AbortController();
    setDisplayFailed(false);
    void viewer.updateVisual({ representation, coloring }, controller.signal).catch(() => {
      if (!controller.signal.aborted) setDisplayFailed(true);
    });
    return () => controller.abort();
  }, [ready, viewer, representation, coloring]);

  useEffect(() => {
    if (ready && viewer) viewer.select(selection?.start ?? null, selection?.end ?? null);
    const scroller = strip.current;
    const active = selection && scroller?.children[selection.end];
    if (!scroller || !(active instanceof HTMLElement)) return;
    if (active.offsetLeft < scroller.scrollLeft) scroller.scrollLeft = active.offsetLeft;
    const right = active.offsetLeft + active.offsetWidth;
    if (right > scroller.scrollLeft + scroller.clientWidth) scroller.scrollLeft = right - scroller.clientWidth;
  }, [ready, selection, viewer]);

  useEffect(() => {
    if (!detail) return;
    function dismiss(event: globalThis.KeyboardEvent) {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector("dialog[open]")) return;
      event.preventDefault();
      closeDetail();
    }
    window.addEventListener("keydown", dismiss);
    return () => window.removeEventListener("keydown", dismiss);
  }, [detail]);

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
  }, [detail]);

  function chooseByKey(event: KeyboardEvent<HTMLButtonElement>, current: number) {
    const last = analysis.residues.length - 1;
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
    choose(index, event.shiftKey, { point: screenPoint(button) }, button);
  }

  const low = selection ? Math.min(selection.start, selection.end) : -1;
  const high = selection ? Math.max(selection.start, selection.end) : -1;
  const first = analysis.residues[low];
  const last = analysis.residues[high];
  const single = first && low === high;
  const selectedSummary = first && last && (single ? `Chain ${first.chain_id} · ${residueName(first)}` :
    `Chain ${first.chain_id} · ${residueName(first)}–${residueName(last)} · ${high - low + 1} residues`);

  return (
    <div className="run-molecule">
      <div className="run-canvas-host" ref={host} aria-hidden={!ready}>
        <canvas ref={element} role="img" aria-label="3D best-scored backbone" tabIndex={ready ? 0 : -1} />
      </div>
      {!ready && <p className="run-molecule-state muted" role="status">
        {unavailable || model?.ready === false ? "3D backbone unavailable." : "Loading saved backbone…"}
      </p>}
      {displayFailed && <p className="run-molecule-state muted" role="status">Display change unavailable.</p>}
      <section className="run-molecule-sequence glass" aria-label="Run sequence">
        <div className="run-sequence-residues" ref={strip} role="group" aria-label="Saved backbone residues">
          {analysis.residues.map((residue) => (
            <button className="text-action run-sequence-residue" type="button" key={residue.index}
              aria-label={`${residueName(residue)} · chain ${residue.chain_id}`}
              aria-pressed={residue.index >= low && residue.index <= high}
              tabIndex={(selection?.end ?? 0) === residue.index ? 0 : -1} disabled={!ready}
              onKeyDown={(event) => chooseByKey(event, residue.index)}
              onClick={(event) => choose(residue.index, event.shiftKey, { point: screenPoint(event.currentTarget) }, event.currentTarget)}>
              <span aria-hidden="true">{residue.number}</span>{residue.code}
            </button>
          ))}
        </div>
        <p className="run-selection-status" role="status">{selectedSummary}</p>
      </section>
      <div className="run-residue-region" ref={detailRegion}>
        {ready && detail && first && last && (
          <section className="run-residue-detail glass" ref={panel} role="dialog" aria-labelledby={label}>
            <header>
              <h2 id={label}>{single ? residueName(first) : `${residueName(first)}–${residueName(last)}`}</h2>
              <button className="text-action" type="button" aria-label="Close residue detail" onClick={closeDetail}>×</button>
            </header>
            <p className="muted">Chain {first.chain_id}
              {single && detail.atomName && ` · Picked ${detail.atomName}`}
              {!single && ` · ${high - low + 1} residues`}
            </p>
            {single ? (
              <>
                <p className="muted">Bonded backbone · {first.atoms.length} atoms</p>
                <BondedResidue analysis={analysis} residue={first} />
                <BackboneFacts analysis={analysis} residue={first} />
              </>
            ) : <p>{analysis.residues.slice(low, high + 1).reduce((total, residue) => total + residue.atoms.length, 0)} backbone atoms</p>}
          </section>
        )}
      </div>
    </div>
  );
}
