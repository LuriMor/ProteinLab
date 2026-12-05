import { Bond, StructureElement, StructureProperties } from "molstar/lib/mol-model/structure.js";
import type { Structure } from "molstar/lib/mol-model/structure.js";
import type { Canvas3D } from "molstar/lib/mol-canvas3d/canvas3d.js";
import { Column } from "molstar/lib/mol-data/db.js";
import { IndexPairBonds } from "molstar/lib/mol-model-formats/structure/property/bonds/index-pair.js";
import { BondType } from "molstar/lib/mol-model/structure/model/types.js";
import type { PluginStateObject } from "molstar/lib/mol-plugin-state/objects.js";
import type { StateObjectSelector } from "molstar/lib/mol-state/index.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import { ButtonsType } from "molstar/lib/mol-util/input/input-observer.js";
import { MarkerAction } from "molstar/lib/mol-util/marker-action.js";
import type { AtomicBondView, RunAnalysisView, RunResidueView } from "../api.generated";
import { initializePreviewContext, mapResidueStructure, residueLocationKey } from "./preview-molstar";

export type WorkspaceRepresentation = "ball-and-stick" | "backbone";
export type WorkspaceColoring = "element" | "sequence";
export type WorkspaceCamera = ReturnType<Canvas3D["camera"]["getSnapshot"]>;
export type WorkspaceVisual = { representation: WorkspaceRepresentation; coloring: WorkspaceColoring };
export type WorkspacePick = { index: number; atomName: string; extend: boolean; point?: { x: number; y: number } };

type StructureRef = StateObjectSelector<PluginStateObject.Molecule.Structure>;
type ResidueMap = ReturnType<typeof mapResidueStructure<RunResidueView>>;

const backboneAtoms = new Map([["N", "N"], ["CA", "C"], ["C", "C"], ["O", "O"]]);
const heavyElements = new Set(["C", "N", "O", "S"]);
const bondOrders = new Map([["SING", 1], ["DOUB", 2]]);

function expectedSavedAtoms(residue: RunResidueView, heavy: boolean) {
  const atoms = new Map<string, string>(residue.atoms.map((atom) => [atom.name, atom.element]));
  if (atoms.size !== residue.atoms.length || (!heavy && atoms.size !== backboneAtoms.size) ||
      [...backboneAtoms].some(([name, element]) => atoms.get(name) !== element) ||
      residue.atoms.some((atom) => !heavyElements.has(atom.element))) {
    throw new Error("Invalid saved residue atom list");
  }
  return atoms;
}

function checkSavedCoordinates(residue: RunResidueView, name: string, location: StructureElement.Location) {
  const { atom } = StructureProperties;
  const source = residue.atoms.find((candidate) => candidate.name === name);
  const actual = [atom.x(location), atom.y(location), atom.z(location)];
  if (!source || source.xyz_angstrom.length !== 3 ||
      actual.some((component, axis) => component !== Math.fround(source.xyz_angstrom[axis]))) {
    throw new Error("Mol* coordinates do not match the verified saved model");
  }
}

function backboneBonds(residues: RunResidueView[]) {
  const bonds: AtomicBondView[] = [];
  let offset = 0;
  let previousCarbon: number | undefined;
  for (const { atoms } of residues) {
    const [nitrogen, alpha, carbon, oxygen] = ["N", "CA", "C", "O"].map((name) =>
      offset + atoms.findIndex((atom) => atom.name === name));
    if (previousCarbon !== undefined) {
      bonds.push({ first: previousCarbon, second: nitrogen, order: "SING", aromatic: false });
    }
    bonds.push({ first: nitrogen, second: alpha, order: "SING", aromatic: false },
      { first: alpha, second: carbon, order: "SING", aromatic: false },
      { first: carbon, second: oxygen, order: "DOUB", aromatic: false });
    previousCarbon = carbon;
    offset += atoms.length;
  }
  return bonds;
}

function installSavedBonds(structure: Structure, analysis: RunAnalysisView, sourceIndices: Map<number, Map<string, number>>) {
  const atoms = analysis.residues.flatMap((residue) => residue.atoms.map((atom) => ({
    index: sourceIndices.get(residue.index)?.get(atom.name) ?? -1,
    position: atom.xyz_angstrom,
  })));
  const bonds = analysis.representation === "heavy_atom" ? analysis.atomic_bonds : backboneBonds(analysis.residues);
  if (!bonds?.length || structure.elementCount !== atoms.length ||
      new Set(atoms.map((atom) => atom.index)).size !== atoms.length ||
      atoms.some((atom) => atom.index < 0 || atom.index >= atoms.length)) {
    throw new Error("Invalid saved structure topology");
  }
  const seen = new Set<string>();
  const endpoints = bonds.map(({ first, second, order, aromatic }) => {
    const a = atoms[first], b = atoms[second];
    const key = `${Math.min(first, second)}:${Math.max(first, second)}`;
    const multiplicity = bondOrders.get(order);
    if (!a || !b || first === second || seen.has(key) || multiplicity === undefined) {
      throw new Error("Invalid saved structure bond");
    }
    seen.add(key);
    return { a: a.index, b: b.index, order: multiplicity,
      distance: Math.hypot(...a.position.map((value, axis) => value - b.position[axis])),
      flag: aromatic ? BondType.Flag.Covalent | BondType.Flag.Aromatic : BondType.Flag.Covalent };
  });
  IndexPairBonds.Provider.set(structure.model, IndexPairBonds.fromData({
    count: atoms.length,
    pairs: {
      indexA: Column.ofIntArray(endpoints.map(({ a }) => a)),
      indexB: Column.ofIntArray(endpoints.map(({ b }) => b)),
      order: Column.ofIntArray(endpoints.map(({ order }) => order)),
      flag: Column.ofIntArray(endpoints.map(({ flag }) => flag)),
      distance: Column.ofFloatArray(endpoints.map(({ distance }) => distance)),
    },
  }));
  // Prevent proximity-derived bonds between overlapping atoms.
  if (structure.bondCount !== bonds.length) throw new Error("Mol* bonds do not match the saved topology");
  return bonds;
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
  let active: { root: StructureRef; component: StructureRef; mapping: ResidueMap; visual: WorkspaceVisual } | undefined;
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
    const residue = location && active.mapping.residues.get(residueLocationKey(location));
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
    }, { tag: "saved-model" });
    if (!visual.obj) throw new Error("Saved representation unavailable");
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
        const data = await plugin.builders.data.rawData({ data: analysis.pdb, label: "Saved model" });
        const trajectory = await builder.parseTrajectory(data, analysis.format);
        if (disposed || operationSignal.aborted) return;
        if (trajectory.obj?.data.frameCount !== 1) throw new Error("Expected one saved model");
        const model = await builder.createModel(trajectory);
        const root = await builder.createStructure(model, { name: "model", params: {} });
        if (!root.obj) throw new Error("Saved model unavailable");
        const heavy = analysis.representation === "heavy_atom";
        const sourceIndices = new Map<number, Map<string, number>>();
        const mapping = mapResidueStructure(root.obj.data, analysis,
          (residue) => {
            sourceIndices.set(residue.index, new Map());
            return expectedSavedAtoms(residue, heavy);
          },
          (residue, name, location) => {
            checkSavedCoordinates(residue, name, location);
            sourceIndices.get(residue.index)?.set(name, location.unit.model.atomicHierarchy.atomSourceIndex.value(location.element));
          });
        const bonds = installSavedBonds(root.obj.data, analysis, sourceIndices);
        let component: StructureRef = root;
        if (options?.onlyResidue !== undefined) {
          const locus = mapping.loci.get(options.onlyResidue);
          if (!locus) throw new Error("Saved residue unavailable");
          const subset = await builder.tryCreateComponent(root, {
            type: { name: "bundle", params: StructureElement.Bundle.fromLoci(locus) },
            nullIfEmpty: true,
            label: "Saved residue atoms",
          }, "saved-residue");
          if (subset?.obj?.data.elementCount !== analysis.residues[options.onlyResidue]?.atoms.length) {
            throw new Error("Invalid saved residue atom subset");
          }
          const start = analysis.residues.slice(0, options.onlyResidue).reduce((count, site) => count + site.atoms.length, 0);
          const end = start + subset.obj.data.elementCount;
          const expected = bonds.filter(({ first, second }) =>
            first >= start && first < end && second >= start && second < end).length;
          if (subset.obj.data.bondCount !== expected) throw new Error("Invalid saved residue bond subset");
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
