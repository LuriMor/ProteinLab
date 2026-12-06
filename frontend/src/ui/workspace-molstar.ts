import { Bond, StructureElement, StructureProperties, Unit } from "molstar/lib/mol-model/structure.js";
import type { Structure } from "molstar/lib/mol-model/structure.js";
import type { Canvas3D } from "molstar/lib/mol-canvas3d/canvas3d.js";
import { Column } from "molstar/lib/mol-data/db.js";
import { OrderedSet } from "molstar/lib/mol-data/int.js";
import { Mat4, Vec3 } from "molstar/lib/mol-math/linear-algebra.js";
import { IndexPairBonds } from "molstar/lib/mol-model-formats/structure/property/bonds/index-pair.js";
import { SecondaryStructureProvider } from "molstar/lib/mol-model-props/computed/secondary-structure.js";
import { DefaultDSSPComputationProps } from "molstar/lib/mol-model-props/computed/secondary-structure/dssp.js";
import { BondType, SecondaryStructureType } from "molstar/lib/mol-model/structure/model/types.js";
import type { PluginStateObject } from "molstar/lib/mol-plugin-state/objects.js";
import { TransformStructureConformation } from "molstar/lib/mol-plugin-state/transforms/model.js";
import { DistanceParams, DistanceRepresentation } from "molstar/lib/mol-repr/shape/loci/distance.js";
import type { DistanceData } from "molstar/lib/mol-repr/shape/loci/distance.js";
import type { StateObjectSelector } from "molstar/lib/mol-state/index.js";
import { SyncRuntimeContext } from "molstar/lib/mol-task/execution/synchronous.js";
import type { ColorTheme } from "molstar/lib/mol-theme/color.js";
import { SecondaryStructureColors } from "molstar/lib/mol-theme/color/secondary-structure.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import { ButtonsType } from "molstar/lib/mol-util/input/input-observer.js";
import { MarkerAction } from "molstar/lib/mol-util/marker-action.js";
import { now } from "molstar/lib/mol-util/now.js";
import type { AtomicBondView, BackboneHydrogenBondView, ReferenceSuperpositionView, RunResidueView } from "../api.generated";
import { initializePreviewContext, mapResidueStructure, residueLocationKey } from "./preview-molstar";

export type WorkspaceRepresentation = "ball-and-stick" | "backbone" | "cartoon" | "cartoon-and-atoms";
export type WorkspaceColoring = "element" | "sequence" | "secondary-structure";
export type ReferenceColoring = WorkspaceColoring | "plddt";
export type WorkspaceLayer = "proteinlab" | "reference";
export type WorkspaceCamera = ReturnType<Canvas3D["camera"]["getSnapshot"]>;
export type WorkspaceResidue = Pick<RunResidueView, "index" | "number" | "chain_id" | "code" | "component_id"> & {
  insertion_code?: string;
  atoms: readonly { name: string; element: string; xyz_angstrom: readonly number[] }[];
};
export type WorkspaceModel = {
  sequence: string;
  format: "pdb" | "mmcif";
  structureText: string;
  representation: "backbone" | "heavy_atom" | "reference";
  residues: readonly WorkspaceResidue[];
  atomicBonds?: AtomicBondView[] | null;
  hydrogenBonds?: BackboneHydrogenBondView[] | null;
  confidence?: number[] | null;
  superposition?: ReferenceSuperpositionView | null;
};
export type WorkspaceVisual = {
  representation: WorkspaceRepresentation;
  coloring: ReferenceColoring;
  showHydrogenBonds?: boolean;
  showDisulfideBonds?: boolean;
};
export type WorkspacePick = { layer: WorkspaceLayer; index: number; atomName?: string; extend: boolean; point?: { x: number; y: number } };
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
type ResidueMap = ReturnType<typeof mapResidueStructure<WorkspaceResidue>>;
type Overlay = keyof typeof overlayColors;
type LayerInput = { layer: WorkspaceLayer; model: WorkspaceModel; visual: WorkspaceVisual };
type LoadOptions = { onlyResidue?: number; camera?: WorkspaceCamera; previewOnly?: boolean };
type LoadedLayer = {
  root: StructureRef;
  component: StructureRef;
  mapping: ResidueMap;
  visual: WorkspaceVisual;
  overlayPairs: ReturnType<typeof bondOverlays>;
  facts?: WorkspaceDisplayFacts;
  primary?: VisualRef;
  combinedAtoms?: VisualRef;
};

const backboneAtoms = new Map([["N", "N"], ["CA", "C"], ["C", "C"], ["O", "O"]]);
const heavyElements = new Set(["C", "N", "O", "S"]);
const bondOrders = new Map([["SING", 1], ["DOUB", 2]]);

function expectedSavedAtoms(residue: WorkspaceResidue, representation: WorkspaceModel["representation"]) {
  const atoms = new Map<string, string>(residue.atoms.map((atom) => [atom.name, atom.element]));
  if (atoms.size !== residue.atoms.length || (representation === "backbone" && atoms.size !== backboneAtoms.size) ||
      [...backboneAtoms].some(([name, element]) => atoms.get(name) !== element) ||
      residue.atoms.some((atom) => !heavyElements.has(atom.element) && (representation !== "reference" || atom.element !== "H"))) {
    throw new Error("Invalid saved residue atom list");
  }
  return atoms;
}

function checkSavedCoordinates(residue: WorkspaceResidue, name: string, location: StructureElement.Location) {
  const { atom } = StructureProperties;
  const source = residue.atoms.find((candidate) => candidate.name === name);
  const actual = [atom.x(location), atom.y(location), atom.z(location)];
  if (!source || source.xyz_angstrom.length !== 3 ||
      actual.some((component, axis) => component !== Math.fround(source.xyz_angstrom[axis]))) {
    throw new Error("Mol* coordinates do not match the verified saved model");
  }
}

function backboneBonds(residues: readonly WorkspaceResidue[]) {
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

function installSavedBonds(structure: Structure, analysis: WorkspaceModel, sourceIndices: Map<number, Map<string, number>>) {
  const atoms = analysis.residues.flatMap((residue) => residue.atoms.map((atom) => ({
    index: sourceIndices.get(residue.index)?.get(atom.name) ?? -1,
    position: atom.xyz_angstrom,
  })));
  const bonds = analysis.representation === "backbone" ? backboneBonds(analysis.residues) : analysis.atomicBonds;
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

function bondOverlays(analysis: WorkspaceModel, mapping: ResidueMap, bonds: AtomicBondView[]) {
  const hydrogen: DistanceData["pairs"] | null = analysis.hydrogenBonds?.map((pair) => {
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

function referenceToModel({ rotation, translation_angstrom: translation }: ReferenceSuperpositionView) {
  if (rotation.length !== 3 || rotation.some((row) => row.length !== 3 || row.some((value) => !Number.isFinite(value))) ||
      translation.length !== 3 || translation.some((value) => !Number.isFinite(value))) {
    throw new Error("Invalid reference superposition");
  }
  // The API maps model row vectors to the reference as xR + t. Invert it for the displayed reference.
  const result = Mat4.identity();
  rotation.forEach((row, i) => {
    row.forEach((value, j) => Mat4.setValue(result, i, j, value));
    Mat4.setValue(result, i, 3, -row.reduce((sum, value, j) => sum + value * translation[j], 0));
  });
  const orthogonal = rotation.every((row, i) => rotation.every((other, j) =>
    Math.abs(row.reduce((sum, value, k) => sum + value * other[k], 0) - (i === j ? 1 : 0)) < 1e-6));
  if (!orthogonal || !Mat4.isRotationAndTranslation(result, 1e-6) || Mat4.determinant(result) < 0.999999) {
    throw new Error("Reference superposition must be a proper rotation");
  }
  return result;
}

function confidenceColor(score: number | undefined) {
  if (score == null) return Color(0xaaaaaa);
  if (score <= 50) return Color(0xff7d45);
  if (score <= 70) return Color(0xffdb13);
  return Color(score <= 90 ? 0x65cbf3 : 0x0053d6);
}

export async function createWorkspaceViewer(
  host: HTMLDivElement,
  element: HTMLCanvasElement,
  onContextLoss: (lost: boolean) => void,
  signal: AbortSignal,
  onPick?: (pick: WorkspacePick | null) => void,
  presentation = false,
) {
  const { plugin, canvas, disconnect } = await initializePreviewContext(host, element, onContextLoss, signal);
  let presentationFrame = 0;
  let presentationResize: ResizeObserver | undefined;
  if (presentation) {
    // Passive landing scenes use the real workspace renderer with bounded GPU work.
    plugin.animationLoop.stop();
    const resize = () => {
      plugin.canvas3dContext?.setProps({ resolutionMode: "scaled", pixelScale: Math.min(1, 960 / Math.max(host.clientWidth, host.clientHeight, 1)), pickScale: .1 });
      plugin.handleResize();
    };
    presentationResize = new ResizeObserver(resize);
    presentationResize.observe(host);
    resize();
    canvas.setProps({ transparentBackground: true, multiSample: { mode: "off" },
      postprocessing: { occlusion: { name: "off", params: {} } } });
  }
  // Updating its representation should retain the user's camera.
  canvas.setProps({ camera: { manualReset: true } });
  const builder = plugin.builders.structure;
  const activeLayers = new Map<WorkspaceLayer, LoadedLayer>();
  const overlays = new Map<Overlay, DistanceRepresentation>();
  let marked: StructureElement.Loci | undefined;
  let queue: Promise<void> = Promise.resolve();
  let disposed = false;
  let confidence = new Map<string, number>();
  let capturePass: ReturnType<Canvas3D["getImagePass"]> | undefined;

  const confidenceFactory: ColorTheme.Factory<{}, "group"> = (_, props) => ({
    factory: confidenceFactory,
    granularity: "group",
    props,
    color: (location) => {
      const atom = Bond.isLocation(location)
        ? StructureElement.Location.create(location.aStructure, location.aUnit, location.aUnit.elements[location.aIndex])
        : location;
      return confidenceColor(StructureElement.Location.is(atom) ? confidence.get(residueLocationKey(atom)) : undefined);
    },
  });
  plugin.representation.structure.themes.colorThemeRegistry.add({
    name: "provider-plddt", label: "Provider pLDDT", category: "Validation", factory: confidenceFactory,
    defaultValues: {}, getParams: () => ({}), isApplicable: () => confidence.size > 0,
  });

  const clicks = onPick && plugin.behaviors.interaction.click.subscribe(({ current, button, page, modifiers }) => {
    if (!activeLayers.size || button !== ButtonsType.Flag.Primary) return;
    const loci = Bond.isLoci(current.loci) && current.loci.bonds.length
      ? Bond.toFirstStructureElementLoci(current.loci) : current.loci;
    const location = StructureElement.Loci.is(loci) ? StructureElement.Loci.getFirstLocation(loci) : undefined;
    const owner = location && [...activeLayers].find(([, layer]) =>
      location.structure === layer.root.obj?.data || location.structure === layer.component.obj?.data);
    const residue = owner && location && owner[1].mapping.residues.get(residueLocationKey(location));
    if (!owner || !location || !residue) {
      onPick(null);
      return;
    }
    const [layer, active] = owner;
    const bounds = element.getBoundingClientRect();
    const ribbon = (active.visual.representation === "cartoon" || active.visual.representation === "cartoon-and-atoms") &&
      current.repr === active.primary?.obj?.data.repr;
    onPick({ layer, index: residue.index, atomName: ribbon ? undefined : StructureProperties.atom.auth_atom_id(location),
      extend: modifiers.shift, point: page && { x: bounds.left + page[0], y: bounds.top + page[1] } });
  });

  function enqueue(action: () => Promise<void>, operationSignal: AbortSignal) {
    const task = queue.then(async () => {
      if (!disposed && !operationSignal.aborted) await action();
    });
    queue = task.catch(() => undefined);
    return task;
  }

  async function render(active: LoadedLayer, { representation, coloring }: WorkspaceVisual, blend: boolean) {
    const { component } = active;
    const color = coloring === "sequence" ? "sequence-id" : coloring === "secondary-structure" ? "secondary-structure" :
      coloring === "plddt" && confidence.size ? "provider-plddt" : blend ? "uniform" : "element-symbol";
    const colorParams = presentation && color === "sequence-id" ? { list: { kind: "interpolate", colors: [Color(0x458af2), Color(0x50cee4), Color(0x49d8a1)] } } : color === "uniform" ? { value: Color(0x60b5ed) } :
      color === "element-symbol" ? { carbonColor: { name: "uniform", params: { value: Color(0xbebebe) } } } :
      coloring !== "secondary-structure" ? {} : { saturation: 0, colors: { name: "custom", params: {
        ...SecondaryStructureColors,
        alphaHelix: Color(secondaryColors.helix), threeTenHelix: Color(secondaryColors.helix), piHelix: Color(secondaryColors.helix),
        betaStrand: Color(secondaryColors.sheet), betaTurn: Color(secondaryColors.turn), bend: Color(secondaryColors.turn),
        turn: Color(secondaryColors.turn), coil: Color(secondaryColors.coil),
      } } };
    const cartoon = representation === "cartoon" || representation === "cartoon-and-atoms";
    const combined = representation === "cartoon-and-atoms";
    const update = plugin.state.data.build();
    const registry = plugin.representation.structure.registry;
    const theme = plugin.representation.structure.themes.colorThemeRegistry.get(color);
    const alpha = blend ? 0.58 : 1;
    active.primary = cartoon ? builder.representation.buildRepresentation(update, component, {
      type: registry.get("cartoon"), typeParams: { ...(presentation ? { quality: "high", linearSegments: 16, radialSegments: 24 } : {}), visuals: ["polymer-trace"], tubularHelices: false, arrowFactor: 1.5, alpha: combined ? alpha * 0.66 : alpha },
      color: theme, colorParams,
    }, { tag: "saved-model" }) : builder.representation.buildRepresentation(update, component, {
      type: registry.get(representation), typeParams: representation === "ball-and-stick" ? { sizeFactor: 0.31, multipleBonds: "off", alpha } : { alpha },
      color: theme, colorParams,
    }, { tag: "saved-model" });
    if (combined) {
      active.combinedAtoms = builder.representation.buildRepresentation(update, component, {
        type: registry.get("ball-and-stick"), typeParams: { sizeFactor: 0.23, multipleBonds: "off", alpha }, color: theme, colorParams,
      }, { tag: "saved-model-combined-atoms" });
    } else if (active.combinedAtoms) {
      update.delete(active.combinedAtoms.ref);
      active.combinedAtoms = undefined;
    }
    await update.commit();
    if (!active.primary.obj || (combined && !active.combinedAtoms?.obj)) throw new Error("Saved representation unavailable");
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

  async function loadLayer(input: LayerInput, operationSignal: AbortSignal, options?: LoadOptions) {
    const { model: analysis, visual, layer } = input;
    const data = await plugin.builders.data.rawData({ data: analysis.structureText, label: layer === "reference" ? "AI reference" : "ProteinLab model" });
    const trajectory = await builder.parseTrajectory(data, analysis.format);
    if (disposed || operationSignal.aborted) return;
    if (trajectory.obj?.data.frameCount !== 1) throw new Error("Expected one saved model");
    const model = await builder.createModel(trajectory);
    let root = await builder.createStructure(model, { name: "model", params: {} });
    if (!root.obj) throw new Error("Saved model unavailable");
    const expected = (residue: WorkspaceResidue) => expectedSavedAtoms(residue, analysis.representation);
    const sourceIndices = new Map<number, Map<string, number>>();
    let mapping = mapResidueStructure(root.obj.data, analysis,
      (residue) => {
        sourceIndices.set(residue.index, new Map());
        return expected(residue);
      },
      (residue, name, location) => {
        checkSavedCoordinates(residue, name, location);
        sourceIndices.get(residue.index)?.set(name, location.unit.model.atomicHierarchy.atomSourceIndex.value(location.element));
      });
    const bonds = installSavedBonds(root.obj.data, analysis, sourceIndices);
    if (analysis.superposition && options?.onlyResidue === undefined) {
      const aligned = plugin.state.data.build().to(root).apply(TransformStructureConformation,
        { transform: { name: "matrix", params: { data: referenceToModel(analysis.superposition), transpose: false } } });
      root = await aligned.commit();
      if (!root.obj || root.obj.data.bondCount !== bonds.length) throw new Error("Aligned structure changed the saved topology");
      mapping = mapResidueStructure(root.obj.data, analysis, expected);
    }
    if (analysis.confidence) {
      if (analysis.confidence.length !== analysis.residues.length ||
          analysis.confidence.some((value) => !Number.isFinite(value) || value < 0 || value > 100)) {
        throw new Error("Invalid provider confidence");
      }
      for (const [key, residue] of mapping.residues) confidence.set(key, analysis.confidence[residue.index]);
    }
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
    } else if (!options?.previewOnly) {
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
    return { root, component, mapping, visual, overlayPairs, facts } satisfies LoadedLayer;
  }

  function loadScene(inputs: readonly LayerInput[], operationSignal: AbortSignal, options?: LoadOptions) {
    return enqueue(async () => {
      activeLayers.clear();
      marked = undefined;
      confidence = new Map();
      removeOverlay("hydrogen");
      removeOverlay("disulfide");
      await plugin.clear();
      for (const input of inputs) {
        const layer = await loadLayer(input, operationSignal, options);
        if (!layer || disposed || operationSignal.aborted) return;
        await render(layer, input.visual, input.layer === "reference" && inputs.length > 1);
        if (input.layer === "proteinlab") await renderOverlays(layer.overlayPairs, input.visual);
        activeLayers.set(input.layer, layer);
      }
      canvas.requestCameraReset({ snapshot: options?.camera, durationMs: 0 });
    }, operationSignal);
  }

  return {
    loadScene,
    load(analysis: WorkspaceModel, visual: WorkspaceVisual, operationSignal: AbortSignal, options?: LoadOptions) {
      return loadScene([{ layer: analysis.representation === "reference" ? "reference" : "proteinlab", model: analysis, visual }],
        operationSignal, options);
    },
    updateVisual(visual: WorkspaceVisual, operationSignal: AbortSignal, layer?: WorkspaceLayer) {
      return enqueue(async () => {
        const key = layer ?? activeLayers.keys().next().value;
        const active = key && activeLayers.get(key);
        if (!active) return;
        if (active.visual.representation !== visual.representation || active.visual.coloring !== visual.coloring) {
          await render(active, visual, key === "reference" && activeLayers.size > 1);
        }
        if (key === "proteinlab" && (active.visual.showHydrogenBonds !== visual.showHydrogenBonds ||
            active.visual.showDisulfideBonds !== visual.showDisulfideBonds)) {
          await renderOverlays(active.overlayPairs, visual);
        }
        active.visual = visual;
      }, operationSignal);
    },
    select(first: number | null, last: number | null, layer?: WorkspaceLayer) {
      if (marked) canvas.mark({ loci: marked }, MarkerAction.Deselect);
      marked = undefined;
      const key = layer ?? activeLayers.keys().next().value;
      const active = key && activeLayers.get(key);
      if (!active || first == null || last == null) return 0;
      const start = Math.min(first, last);
      const end = Math.max(first, last);
      for (let index = start; index <= end; index++) {
        const loci = active.mapping.loci.get(index);
        if (loci) marked = marked ? StructureElement.Loci.union(marked, loci) : loci;
      }
      if (marked) canvas.mark({ loci: marked }, MarkerAction.Select);
      return marked ? StructureElement.Loci.size(marked) : 0;
    },
    fit() {
      if (activeLayers.size) canvas.requestCameraReset({ durationMs: 0 });
    },
    camera() {
      return activeLayers.size > 0 ? canvas.camera.getSnapshot() : undefined;
    },
    facts(layer?: WorkspaceLayer) {
      const key = layer ?? activeLayers.keys().next().value;
      return key ? activeLayers.get(key)?.facts : undefined;
    },
    setPresentationSpin(enabled: boolean) {
      if (!presentation || disposed) return;
      cancelAnimationFrame(presentationFrame);
      plugin.animationLoop.stop();
      canvas.setProps({ trackball: { animate: enabled ? { name: "spin", params: { speed: .012, axis: Vec3.create(0, 1, 0) } } : { name: "off", params: {} } } });
      let previous = 0;
      const draw = (time: number) => {
        if (disposed) return;
        if (time - previous >= 40) {
          canvas.tick(now(), { isSynchronous: true });
          previous = time;
        }
        if (enabled) presentationFrame = requestAnimationFrame(draw);
      };
      draw(performance.now());
    },
    capturePNG(width: number, height: number) {
      const task = queue.then(async () => {
        if (!activeLayers.size || disposed || canvas.webgl.isContextLost) throw new Error("Molecular image unavailable");
        if (![width, height].every((value) => Number.isInteger(value) && value > 0 && value <= 1024)) {
          throw new Error("Invalid molecular image dimensions");
        }
        capturePass ??= canvas.getImagePass({ transparentBackground: true,
          cameraHelper: { axes: { name: "off", params: {} } },
          multiSample: { ...canvas.props.multiSample, mode: "off" } });
        plugin.animationLoop.stop({ noDraw: true });
        try {
          canvas.tick(now(), { isSynchronous: true, manualDraw: true });
          const pixels = await capturePass.getImageData(SyncRuntimeContext, width, height);
          const output = document.createElement("canvas");
          output.width = width;
          output.height = height;
          const drawing = output.getContext("2d");
          if (!drawing) throw new Error("Molecular image encoding unavailable");
          drawing.putImageData(pixels, 0, 0);
          return output.toDataURL("image/png");
        } finally {
          if (!disposed) plugin.animationLoop.start({ immediate: true });
        }
      });
      queue = task.then(() => undefined, () => undefined);
      return task;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      cancelAnimationFrame(presentationFrame);
      presentationResize?.disconnect();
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
