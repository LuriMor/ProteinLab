import { OrderedSet, Segmentation } from "molstar/lib/mol-data/int.js";
import { StructureElement, StructureProperties, Unit } from "molstar/lib/mol-model/structure.js";
import type { Structure } from "molstar/lib/mol-model/structure.js";
import { PluginConfig } from "molstar/lib/mol-plugin/config.js";
import { PluginContext } from "molstar/lib/mol-plugin/context.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import type { PreviewResidueView } from "../api.generated";

const modelNumber = 1;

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

type ResidueIdentity = Pick<PreviewResidueView, "index" | "number" | "chain_id" | "code" | "component_id"> & { insertion_code?: string };

export function mapResidueStructure<R extends ResidueIdentity>(
  structure: Structure,
  source: { sequence: string; residues: readonly R[] },
  expectedAtoms: (residue: R) => ReadonlyMap<string, string>,
  checkAtom?: (residue: R, name: string, location: StructureElement.Location) => void,
) {
  const residues = new Map(source.residues.map((residue) => [
    residueKey(modelNumber, residue.chain_id, residue.number, residue.insertion_code ?? ""), residue,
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
      if (!residue || loci.has(residue.index)) throw new Error("Structure does not match residue mapping");
      const expected = expectedAtoms(residue);
      if (end - start !== expected.size) {
        throw new Error("Structure does not match residue atom count");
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
  if (loci.size !== residues.size) throw new Error("Structure is missing residues");
  return { residues, loci };
}

export async function initializePreviewContext(
  host: HTMLDivElement,
  element: HTMLCanvasElement,
  onContextLoss: (lost: boolean) => void,
  signal: AbortSignal,
) {
  const canvasColor = getComputedStyle(host).getPropertyValue("--canvas").trim();
  const background = /^#[\da-f]{6}$/i.test(canvasColor) ? Number.parseInt(canvasColor.slice(1), 16) : 0x171717;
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
      renderer: { backgroundColor: Color(background), selectColor: Color(0xffc571), selectStrength: 0.5 },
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
