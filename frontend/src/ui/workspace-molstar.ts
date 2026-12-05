import { Bond, StructureElement, StructureProperties } from "molstar/lib/mol-model/structure.js";
import type { Canvas3D } from "molstar/lib/mol-canvas3d/canvas3d.js";
import type { PluginStateObject } from "molstar/lib/mol-plugin-state/objects.js";
import type { StateObjectSelector } from "molstar/lib/mol-state/index.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import { ButtonsType } from "molstar/lib/mol-util/input/input-observer.js";
import { MarkerAction } from "molstar/lib/mol-util/marker-action.js";
import type { RunAnalysisView, RunResidueView } from "../api.generated";
import { backboneLocationKey, initializePreviewContext, mapBackboneStructure } from "./preview-molstar";

export type WorkspaceRepresentation = "ball-and-stick" | "backbone";
export type WorkspaceColoring = "element" | "sequence";
export type WorkspaceCamera = ReturnType<Canvas3D["camera"]["getSnapshot"]>;
export type WorkspaceVisual = { representation: WorkspaceRepresentation; coloring: WorkspaceColoring };
export type WorkspacePick = { index: number; atomName: string; extend: boolean; point?: { x: number; y: number } };

type StructureRef = StateObjectSelector<PluginStateObject.Molecule.Structure>;
type BackboneMap = ReturnType<typeof mapBackboneStructure<RunResidueView>>;

function checkSavedCoordinates(residue: RunResidueView, name: string, location: StructureElement.Location) {
  const { atom } = StructureProperties;
  const source = residue.atoms.find((candidate) => candidate.name === name);
  const actual = [atom.x(location), atom.y(location), atom.z(location)];
  if (!source || residue.atoms.length !== 4 || source.xyz_angstrom.length !== 3 || source.element !== atom.type_symbol(location) ||
      actual.some((component, axis) => component !== Math.fround(source.xyz_angstrom[axis]))) {
    throw new Error("Mol* coordinates do not match the verified saved backbone");
  }
}

export async function createWorkspaceViewer(
  host: HTMLDivElement,
  element: HTMLCanvasElement,
  onContextLoss: (lost: boolean) => void,
  signal: AbortSignal,
  onPick?: (pick: WorkspacePick | null) => void,
) {
  const { plugin, canvas, disconnect } = await initializePreviewContext(host, element, onContextLoss, signal);
  // Updating its representation should retain the user's camera.
  canvas.setProps({ camera: { manualReset: true } });
  const builder = plugin.builders.structure;
  let active: { root: StructureRef; component: StructureRef; mapping: BackboneMap; visual: WorkspaceVisual } | undefined;
  let marked: StructureElement.Loci | undefined;
  let queue: Promise<void> = Promise.resolve();
  let disposed = false;

  const clicks = onPick && plugin.behaviors.interaction.click.subscribe(({ current, button, page, modifiers }) => {
    const structure = active?.root.obj?.data;
    if (!active || !structure || button !== ButtonsType.Flag.Primary) return;
    const loci = Bond.isLoci(current.loci) && current.loci.bonds.length
      ? Bond.toFirstStructureElementLoci(current.loci) : current.loci;
    const location = StructureElement.Loci.is(loci) && loci.structure === structure
      ? StructureElement.Loci.getFirstLocation(loci) : undefined;
    const residue = location && active.mapping.residues.get(backboneLocationKey(location));
    if (!location || !residue) {
      onPick(null);
      return;
    }
    const bounds = element.getBoundingClientRect();
    onPick({ index: residue.index, atomName: StructureProperties.atom.auth_atom_id(location),
      extend: modifiers.shift, point: page && { x: bounds.left + page[0], y: bounds.top + page[1] } });
  });

  function enqueue(action: () => Promise<void>, operationSignal: AbortSignal) {
    const task = queue.then(async () => {
      if (!disposed && !operationSignal.aborted) await action();
    });
    queue = task.catch(() => undefined);
    return task;
  }

  async function render(component: StructureRef, { representation, coloring }: WorkspaceVisual) {
    const visual = await builder.representation.addRepresentation(component, {
      type: representation,
      typeParams: representation === "ball-and-stick" ? { sizeFactor: 0.31, multipleBonds: "off" } : {},
      color: coloring === "sequence" ? "sequence-id" : "element-symbol",
      colorParams: coloring === "element" ? { carbonColor: { name: "uniform", params: { value: Color(0xbebebe) } } } : {},
    }, { tag: "saved-backbone" });
    if (!visual.obj) throw new Error("Backbone representation unavailable");
    canvas.commit(true);
    if (marked) canvas.mark({ loci: marked }, MarkerAction.Select);
  }

  return {
    load(analysis: RunAnalysisView, visual: WorkspaceVisual, operationSignal: AbortSignal,
      options?: { onlyResidue?: number; camera?: WorkspaceCamera }) {
      return enqueue(async () => {
        active = undefined;
        marked = undefined;
        await plugin.clear();
        const data = await plugin.builders.data.rawData({ data: analysis.pdb, label: "Best-scored backbone" });
        const trajectory = await builder.parseTrajectory(data, analysis.format);
        if (disposed || operationSignal.aborted) return;
        if (trajectory.obj?.data.frameCount !== 1) throw new Error("Expected one saved backbone model");
        const model = await builder.createModel(trajectory);
        const root = await builder.createStructure(model, { name: "model", params: {} });
        if (!root.obj) throw new Error("Saved backbone unavailable");
        const mapping = mapBackboneStructure(root.obj.data, analysis, checkSavedCoordinates);
        let component: StructureRef = root;
        if (options?.onlyResidue !== undefined) {
          const locus = mapping.loci.get(options.onlyResidue);
          if (!locus) throw new Error("Saved residue unavailable");
          const subset = await builder.tryCreateComponent(root, {
            type: { name: "bundle", params: StructureElement.Bundle.fromLoci(locus) },
            nullIfEmpty: true,
            label: "Saved residue backbone",
          }, "saved-residue");
          if (subset?.obj?.data.elementCount !== 4) throw new Error("Invalid saved residue atom subset");
          component = subset;
        }
        if (disposed || operationSignal.aborted) return;
        await render(component, visual);
        active = { root, component, mapping, visual };
        canvas.requestCameraReset({ snapshot: options?.camera, durationMs: 0 });
      }, operationSignal);
    },
    updateVisual(visual: WorkspaceVisual, operationSignal: AbortSignal) {
      return enqueue(async () => {
        if (!active || (active.visual.representation === visual.representation && active.visual.coloring === visual.coloring)) return;
        await render(active.component, visual);
        active.visual = visual;
      }, operationSignal);
    },
    select(first: number | null, last: number | null) {
      if (marked) canvas.mark({ loci: marked }, MarkerAction.Deselect);
      marked = undefined;
      if (!active || first == null || last == null) return;
      const start = Math.min(first, last);
      const end = Math.max(first, last);
      for (let index = start; index <= end; index++) {
        const loci = active.mapping.loci.get(index);
        if (loci) marked = marked ? StructureElement.Loci.union(marked, loci) : loci;
      }
      if (marked) canvas.mark({ loci: marked }, MarkerAction.Select);
    },
    fit() {
      if (active) canvas.requestCameraReset({ durationMs: 0 });
    },
    camera() {
      return active && canvas.camera.getSnapshot();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      clicks?.unsubscribe();
      disconnect();
      void queue.then(() => plugin.dispose());
    },
  };
}

export type WorkspaceViewer = Awaited<ReturnType<typeof createWorkspaceViewer>>;
