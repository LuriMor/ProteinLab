import { Bond, StructureElement, StructureProperties, Unit } from "molstar/lib/mol-model/structure.js";
import type { Structure } from "molstar/lib/mol-model/structure.js";
import type { Canvas3D } from "molstar/lib/mol-canvas3d/canvas3d.js";
import { Column } from "molstar/lib/mol-data/db.js";
import { OrderedSet } from "molstar/lib/mol-data/int.js";
import { IndexPairBonds } from "molstar/lib/mol-model-formats/structure/property/bonds/index-pair.js";
import { SecondaryStructureProvider } from "molstar/lib/mol-model-props/computed/secondary-structure.js";
import { DefaultDSSPComputationProps } from "molstar/lib/mol-model-props/computed/secondary-structure/dssp.js";
import { BondType, SecondaryStructureType } from "molstar/lib/mol-model/structure/model/types.js";
import type { PluginStateObject } from "molstar/lib/mol-plugin-state/objects.js";
import { DistanceParams, DistanceRepresentation } from "molstar/lib/mol-repr/shape/loci/distance.js";
import type { DistanceData } from "molstar/lib/mol-repr/shape/loci/distance.js";
import type { StateObjectSelector } from "molstar/lib/mol-state/index.js";
import { SyncRuntimeContext } from "molstar/lib/mol-task/execution/synchronous.js";
import { SecondaryStructureColors } from "molstar/lib/mol-theme/color/secondary-structure.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import { ButtonsType } from "molstar/lib/mol-util/input/input-observer.js";
import { MarkerAction } from "molstar/lib/mol-util/marker-action.js";
import type { AtomicBondView, RunAnalysisView, RunResidueView } from "../api.generated";
import { initializePreviewContext, mapResidueStructure, residueLocationKey } from "./preview-molstar";

export type WorkspaceRepresentation = "ball-and-stick" | "backbone" | "cartoon" | "cartoon-and-atoms";
export type WorkspaceColoring = "element" | "sequence" | "secondary-structure";
export type WorkspaceCamera = ReturnType<Canvas3D["camera"]["getSnapshot"]>;
export type WorkspaceVisual = {
  representation: WorkspaceRepresentation;
  coloring: WorkspaceColoring;
  showHydrogenBonds?: boolean;
  showDisulfideBonds?: boolean;
};
export type WorkspacePick = { index: number; atomName?: string; extend: boolean; point?: { x: number; y: number } };
export type WorkspaceDisplayFacts = {
  secondary: readonly string[];
  hydrogenBonds: number | null;
  disulfideBonds: number | null;
  colors: typeof secondaryColors;
};

const secondaryColors = { helix: 0xc89aff, sheet: 0xffcb66, turn: 0x69ccb8, coil: 0xb8beca } as const;
const overlayColors = { hydrogen: 0x62cfff, disulfide: 0xffa44d };

type StructureRef = StateObjectSelector<PluginStateObject.Molecule.Structure>;
type VisualRef = StateObjectSelector<PluginStateObject.Molecule.Structure.Representation3D>;
type ResidueMap = ReturnType<typeof mapResidueStructure<RunResidueView>>;
type Overlay = keyof typeof overlayColors;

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

function secondaryName(structure: Structure, residue: StructureElement.Loci) {
  const location = StructureElement.Loci.getFirstLocation(residue);
  if (!location || !Unit.isAtomic(location.unit)) throw new Error("Missing residue for DSSP assignment");
  const data = SecondaryStructureProvider.get(structure).value?.get(location.unit.invariantId);
  if (!data) throw new Error("DSSP assignment unavailable");
  const index = data.getIndex(location.unit.residueIndex[location.element]);
  if (index < 0 || index >= data.type.length) throw new Error("DSSP residue mapping unavailable");
  switch (data.type[index]) {
    case SecondaryStructureType.SecondaryStructureDssp.H: return "Alpha helix";
    case SecondaryStructureType.SecondaryStructureDssp.G: return "3₁₀ helix";
    case SecondaryStructureType.SecondaryStructureDssp.I: return "Pi helix";
    case SecondaryStructureType.SecondaryStructureDssp.E: return "Beta strand";
    case SecondaryStructureType.SecondaryStructureDssp.B: return "Beta bridge";
    case SecondaryStructureType.SecondaryStructureDssp.T: return "Hydrogen-bonded turn";
    case SecondaryStructureType.SecondaryStructureDssp.S: return "Bend";
    default: return "Coil";
  }
}

function atomLocus(mapping: ResidueMap, residueIndex: number, name: string) {
  const residue = mapping.loci.get(residueIndex);
  const range = residue?.elements[0];
  if (!residue || !range) throw new Error("Missing saved bond residue");
  const location = StructureElement.Location.create(residue.structure, range.unit);
  for (let i = 0; i < OrderedSet.size(range.indices); i++) {
    const index = OrderedSet.getAt(range.indices, i);
    location.element = range.unit.elements[index];
    if (StructureProperties.atom.auth_atom_id(location) === name) {
      return StructureElement.Loci(residue.structure, [{ unit: range.unit, indices: OrderedSet.ofSingleton(index) }]);
    }
  }
  throw new Error("Missing saved bond atom");
}

function bondOverlays(analysis: RunAnalysisView, mapping: ResidueMap, bonds: AtomicBondView[]) {
  const hydrogen: DistanceData["pairs"] | null = analysis.hydrogen_bonds?.map((pair) => {
    if (pair.donor_index === pair.acceptor_index) throw new Error("Invalid backbone H-bond pair");
    const n = atomLocus(mapping, pair.donor_index, "N"), o = atomLocus(mapping, pair.acceptor_index, "O");
    const a = StructureElement.Loci.getFirstLocation(n)!, b = StructureElement.Loci.getFirstLocation(o)!;
    const atom = StructureProperties.atom;
    const distance = Math.hypot(atom.x(a) - atom.x(b), atom.y(a) - atom.y(b), atom.z(a) - atom.z(b));
    // The diagnostic may use independently rounded mmCIF coordinates.
    if (Math.abs(distance - pair.oxygen_nitrogen_angstrom) > 0.002) throw new Error("H-bond endpoints differ from the saved diagnostic");
    return { loci: [n, o] };
  }) ?? null;
  if (analysis.representation !== "heavy_atom") return { hydrogen, disulfide: null };
  const atoms = analysis.residues.flatMap((residue) => residue.atoms.map((atom) => ({ residue, atom })));
  const disulfide: DistanceData["pairs"] = [];
  for (const { first, second, order } of bonds) {
    const a = atoms[first], b = atoms[second];
    if (a.atom.element !== "S" || b.atom.element !== "S") continue;
    if (order !== "SING" || a.residue.index === b.residue.index ||
        [a, b].some(({ atom, residue }) => atom.name !== "SG" || residue.component_id !== "CYS")) {
      throw new Error("Invalid declared disulfide bond");
    }
    disulfide.push({ loci: [atomLocus(mapping, a.residue.index, "SG"), atomLocus(mapping, b.residue.index, "SG")] });
  }
  return { hydrogen, disulfide };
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
  let active: {
    root: StructureRef;
    component: StructureRef;
    mapping: ResidueMap;
    visual: WorkspaceVisual;
    overlayPairs: ReturnType<typeof bondOverlays>;
    facts?: WorkspaceDisplayFacts;
  } | undefined;
  let primary: VisualRef | undefined;
  let combinedAtoms: VisualRef | undefined;
  const overlays = new Map<Overlay, DistanceRepresentation>();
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
    const ribbon = (active.visual.representation === "cartoon" || active.visual.representation === "cartoon-and-atoms") &&
      current.repr === primary?.obj?.data.repr;
    onPick({ index: residue.index, atomName: ribbon ? undefined : StructureProperties.atom.auth_atom_id(location),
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
    const color = coloring === "sequence" ? "sequence-id" : coloring === "element" ? "element-symbol" : "secondary-structure";
    const colorParams = coloring === "element" ? { carbonColor: { name: "uniform", params: { value: Color(0xbebebe) } } } :
      coloring === "sequence" ? {} : { saturation: 0, colors: { name: "custom", params: {
        ...SecondaryStructureColors,
        alphaHelix: Color(secondaryColors.helix), threeTenHelix: Color(secondaryColors.helix), piHelix: Color(secondaryColors.helix),
        betaStrand: Color(secondaryColors.sheet), betaTurn: Color(secondaryColors.turn), bend: Color(secondaryColors.turn),
        turn: Color(secondaryColors.turn), coil: Color(secondaryColors.coil),
      } } };
    const cartoon = representation === "cartoon" || representation === "cartoon-and-atoms";
    const combined = representation === "cartoon-and-atoms";
    const update = plugin.state.data.build();
    primary = cartoon ? builder.representation.buildRepresentation(update, component, {
      type: "cartoon", typeParams: { visuals: ["polymer-trace"], tubularHelices: false, arrowFactor: 1.5, alpha: combined ? 0.66 : 1 },
      color, colorParams,
    }, { tag: "saved-model" }) : builder.representation.buildRepresentation(update, component, {
      type: representation, typeParams: representation === "ball-and-stick" ? { sizeFactor: 0.31, multipleBonds: "off" } : {},
      color, colorParams,
    }, { tag: "saved-model" });
    if (combined) {
      combinedAtoms = builder.representation.buildRepresentation(update, component, {
        type: "ball-and-stick", typeParams: { sizeFactor: 0.23, multipleBonds: "off" }, color, colorParams,
      }, { tag: "saved-model-combined-atoms" });
    } else if (combinedAtoms) {
      update.delete(combinedAtoms.ref);
      combinedAtoms = undefined;
    }
    await update.commit();
    if (!primary.obj || (combined && !combinedAtoms?.obj)) throw new Error("Saved representation unavailable");
    canvas.commit(true);
    if (marked) canvas.mark({ loci: marked }, MarkerAction.Select);
  }

  function removeOverlay(layer: Overlay) {
    const overlay = overlays.get(layer);
    if (!overlay) return;
    overlays.delete(layer);
    canvas.remove(overlay);
    overlay.destroy();
  }

  async function renderOverlays(pairs: ReturnType<typeof bondOverlays>, visual: WorkspaceVisual) {
    const enabled = { hydrogen: visual.showHydrogenBonds, disulfide: visual.showDisulfideBonds };
    for (const layer of ["hydrogen", "disulfide"] as const) {
      const group = pairs[layer];
      if (!enabled[layer] || !group?.length) {
        removeOverlay(layer);
        continue;
      }
      if (overlays.has(layer)) continue;
      const overlay = DistanceRepresentation({ webgl: canvas.webgl, ...plugin.representation.structure.themes }, () => DistanceParams);
      try {
        await overlay.createOrUpdate({ visuals: ["lines"], linesColor: Color(overlayColors[layer]),
          linesSize: 2, lineSizeAttenuation: false, dashLength: layer === "hydrogen" ? 0.22 : 0.84 }, { pairs: group }).run();
        overlay.setState({ pickable: false, markerActions: MarkerAction.None });
        canvas.add(overlay);
        overlays.set(layer, overlay);
      } catch (error) {
        overlay.destroy();
        throw error;
      }
    }
    canvas.commit(true);
  }

  return {
    load(analysis: RunAnalysisView, visual: WorkspaceVisual, operationSignal: AbortSignal,
      options?: { onlyResidue?: number; camera?: WorkspaceCamera }) {
      return enqueue(async () => {
        active = undefined;
        marked = undefined;
        primary = combinedAtoms = undefined;
        removeOverlay("hydrogen");
        removeOverlay("disulfide");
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
        let facts: WorkspaceDisplayFacts | undefined;
        let overlayPairs: ReturnType<typeof bondOverlays> = { hydrogen: null, disulfide: null };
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
        } else {
          const structure = root.obj.data;
          await SecondaryStructureProvider.attach({ runtime: SyncRuntimeContext, assetManager: plugin.managers.asset }, structure,
            { type: { name: "dssp", params: DefaultDSSPComputationProps } });
          overlayPairs = bondOverlays(analysis, mapping, bonds);
          facts = {
            secondary: analysis.residues.map(({ index }) => secondaryName(structure, mapping.loci.get(index)!)),
            hydrogenBonds: overlayPairs.hydrogen?.length ?? null,
            disulfideBonds: overlayPairs.disulfide?.length ?? null,
            colors: secondaryColors,
          };
        }
        if (disposed || operationSignal.aborted) return;
        await render(component, visual);
        await renderOverlays(overlayPairs, visual);
        active = { root, component, mapping, visual, overlayPairs, facts };
        canvas.requestCameraReset({ snapshot: options?.camera, durationMs: 0 });
      }, operationSignal);
    },
    updateVisual(visual: WorkspaceVisual, operationSignal: AbortSignal) {
      return enqueue(async () => {
        if (!active) return;
        if (active.visual.representation !== visual.representation || active.visual.coloring !== visual.coloring) {
          await render(active.component, visual);
        }
        if (active.visual.showHydrogenBonds !== visual.showHydrogenBonds || active.visual.showDisulfideBonds !== visual.showDisulfideBonds) {
          await renderOverlays(active.overlayPairs, visual);
        }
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
    facts() {
      return active?.facts;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      clicks?.unsubscribe();
      disconnect();
      void queue.then(() => {
        removeOverlay("hydrogen");
        removeOverlay("disulfide");
        plugin.dispose();
      });
    },
  };
}

export type WorkspaceViewer = Awaited<ReturnType<typeof createWorkspaceViewer>>;
