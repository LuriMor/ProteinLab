import { OrderedSet, Segmentation } from "molstar/lib/mol-data/int.js";
import { Bond, StructureElement, StructureProperties, Unit } from "molstar/lib/mol-model/structure.js";
import type { Structure } from "molstar/lib/mol-model/structure.js";
import { PluginConfig } from "molstar/lib/mol-plugin/config.js";
import { PluginContext } from "molstar/lib/mol-plugin/context.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import { ButtonsType } from "molstar/lib/mol-util/input/input-observer.js";
import { MarkerAction } from "molstar/lib/mol-util/marker-action.js";
import type { PreviewResidueView, PreviewView } from "../api.generated";

const modelNumber = 1;
const backboneAtoms = new Map([["N", "N"], ["CA", "C"], ["C", "C"], ["O", "O"]]);

function residueKey(model: number, chain: string, number: number, insertion: string) {
  return JSON.stringify([model, chain, number, insertion]);
}

export function residueLocationKey(location: StructureElement.Location) {
  return residueKey(
    StructureProperties.unit.model_num(location),
    StructureProperties.chain.auth_asym_id(location),
    StructureProperties.residue.auth_seq_id(location),
    StructureProperties.residue.pdbx_PDB_ins_code(location).trim(),
  );
}

type ResidueIdentity = Pick<PreviewResidueView, "index" | "number" | "chain_id" | "code" | "component_id">;

export function mapResidueStructure<R extends ResidueIdentity>(
  structure: Structure,
  source: { sequence: string; residues: readonly R[] },
  expectedAtoms: (residue: R) => ReadonlyMap<string, string> = () => backboneAtoms,
  checkAtom?: (residue: R, name: string, location: StructureElement.Location) => void,
) {
  const residues = new Map(source.residues.map((residue) => [
    residueKey(modelNumber, residue.chain_id, residue.number, ""), residue,
  ]));
  if (residues.size !== source.sequence.length || source.residues.length !== residues.size ||
      source.residues.some((residue, index) => residue.index !== index || residue.code !== source.sequence[index])) {
    throw new Error("Invalid residue mapping");
  }

  const loci = new Map<number, StructureElement.Loci>();
  for (const unit of structure.units) {
    if (!Unit.isAtomic(unit)) throw new Error("Unexpected molecular unit");
    const atoms = Segmentation.transientSegments(unit.model.atomicHierarchy.residueAtomSegments, unit.elements);
    const location = StructureElement.Location.create(structure, unit);
    while (atoms.hasNext) {
      const { start, end } = atoms.move();
      location.element = unit.elements[start];
      const residue = residues.get(residueLocationKey(location));
      if (!residue || loci.has(residue.index)) throw new Error("PDB does not match residue mapping");
      const expected = expectedAtoms(residue);
      if (end - start !== expected.size) {
        throw new Error("PDB does not match residue atom count");
      }
      const seen = new Set<string>();
      for (let atom = start; atom < end; atom++) {
        location.element = unit.elements[atom];
        const name = StructureProperties.atom.auth_atom_id(location);
        if (seen.has(name) || expected.get(name) !== StructureProperties.atom.type_symbol(location) ||
            StructureProperties.atom.auth_comp_id(location) !== residue.component_id) {
          throw new Error("Unexpected residue atom");
        }
        seen.add(name);
        checkAtom?.(residue, name, location);
      }
      const indices = OrderedSet.ofBounds(start as StructureElement.UnitIndex, end as StructureElement.UnitIndex);
      loci.set(residue.index, StructureElement.Loci(structure, [{ unit, indices }]));
    }
  }
  if (loci.size !== residues.size) throw new Error("PDB is missing residues");
  return { residues, loci };
}

export async function initializePreviewContext(
  host: HTMLDivElement,
  element: HTMLCanvasElement,
  onContextLoss: (lost: boolean) => void,
  signal: AbortSignal,
) {
  const plugin = new PluginContext({
    behaviors: [],
    config: [
      [PluginConfig.VolumeStreaming.Enabled, false],
      [PluginConfig.General.AllowMajorPerformanceCaveat, true],
      [PluginConfig.General.PowerPreference, "low-power"],
      [PluginConfig.General.PickScale, 0.5],
    ],
    canvas3d: {
      camera: { mode: "orthographic", helper: { axes: { name: "off", params: {} } } },
      cameraResetDurationMs: 0,
      renderer: { backgroundColor: Color(0x191919), selectColor: Color(0xffc571), selectStrength: 0.5 },
      marking: { selectEdgeColor: Color(0xffc571) },
      trackball: { staticMoving: true },
    },
  });
  // Mol* exposes both the initialization calls and separate ready promises.
  void plugin.initialized.catch(() => undefined);
  void plugin.canvas3dInitialized.catch(() => undefined);
  try {
    await plugin.init();
    signal.throwIfAborted();
    if (!(await plugin.initViewerAsync(element, host)) || !plugin.canvas3d) throw new Error("WebGL unavailable");
    signal.throwIfAborted();
  } catch (error) {
    plugin.dispose();
    throw error;
  }

  const canvas = plugin.canvas3d;
  const resize = new ResizeObserver(plugin.handleResize);
  resize.observe(host);
  const lost = plugin.canvas3dContext?.contextLost?.subscribe(() => onContextLoss(true));
  const restored = canvas.webgl.contextRestored.subscribe(() => onContextLoss(false));
  return {
    plugin,
    canvas,
    disconnect() {
      lost?.unsubscribe();
      restored.unsubscribe();
      resize.disconnect();
    },
  };
}

export async function createPreviewViewer(
  host: HTMLDivElement,
  element: HTMLCanvasElement,
  onPick: (preview: PreviewView, index: number | null) => void,
  onContextLoss: (lost: boolean) => void,
  signal: AbortSignal,
) {
  const { plugin, canvas, disconnect } = await initializePreviewContext(host, element, onContextLoss, signal);
  let active: (ReturnType<typeof mapResidueStructure<PreviewResidueView>> & { preview: PreviewView; structure: Structure }) | undefined;
  let marked: StructureElement.Loci | undefined;
  let queue: Promise<void> = Promise.resolve();
  let disposed = false;

  const click = plugin.behaviors.interaction.click.subscribe(({ current, button }) => {
    if (!active || button !== ButtonsType.Flag.Primary) return;
    const { loci } = current;
    const atoms = Bond.isLoci(loci) && loci.bonds.length ? Bond.toFirstStructureElementLoci(loci) : loci;
    const location = StructureElement.Loci.is(atoms) && atoms.structure === active.structure
      ? StructureElement.Loci.getFirstLocation(atoms) : undefined;
    onPick(active.preview, location ? active.residues.get(residueLocationKey(location))?.index ?? null : null);
  });
  return {
    load(preview: PreviewView, loadSignal: AbortSignal) {
      // The plugin owns one mutable data tree. Serialize edits and abandon superseded loads.
      const task = queue.then(async () => {
        if (disposed || loadSignal.aborted) return;
        active = undefined;
        marked = undefined;
        await plugin.clear();
        const data = await plugin.builders.data.rawData({ data: preview.pdb, label: "Initial backbone" });
        const builder = plugin.builders.structure;
        const trajectory = await builder.parseTrajectory(data, preview.format);
        if (disposed || loadSignal.aborted) return;
        const model = await builder.createModel(trajectory);
        const root = await builder.createStructure(model, { name: "model", params: {} });
        const structure = root.obj?.data;
        if (!structure || trajectory.obj?.data.frameCount !== 1) throw new Error("Invalid preview model");
        const mapping = mapResidueStructure(structure, preview);
        const representation = await builder.representation.addRepresentation(root, {
          type: "ball-and-stick",
          typeParams: { sizeFactor: 0.3, multipleBonds: "off" },
          color: "element-symbol",
          colorParams: { carbonColor: { name: "uniform", params: { value: Color(0xbebebe) } } },
        });
        if (!representation.obj) throw new Error("Preview representation unavailable");
        if (disposed || loadSignal.aborted) return;
        active = { ...mapping, structure, preview };
        canvas.commit(true);
        canvas.requestCameraReset({ durationMs: 0 });
      });
      queue = task.catch(() => undefined);
      return task;
    },
    select(preview: PreviewView, index: number | null) {
      if (!active || active.preview !== preview) return;
      if (marked) canvas.mark({ loci: marked }, MarkerAction.Deselect);
      marked = index == null ? undefined : active.loci.get(index);
      if (marked) canvas.mark({ loci: marked }, MarkerAction.Select);
    },
    fit() {
      canvas.requestCameraReset({ durationMs: 0 });
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      click.unsubscribe();
      disconnect();
      void queue.then(() => plugin.dispose());
    },
  };
}

export type PreviewViewer = Awaited<ReturnType<typeof createPreviewViewer>>;
