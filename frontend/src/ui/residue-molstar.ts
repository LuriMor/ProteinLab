import { StructureElement, StructureProperties, Unit } from "molstar/lib/mol-model/structure.js";
import type { Structure } from "molstar/lib/mol-model/structure.js";
import { BondType } from "molstar/lib/mol-model/structure/model/types.js";
import { Color } from "molstar/lib/mol-util/color/index.js";
import type { ResidueChemistryView } from "../api.generated";
import { initializePreviewContext } from "./preview-molstar";

const bondOrders = new Map([["SING", 1], ["DOUB", 2]]);
const id = /^[A-Z][A-Z0-9]*$/;
const stereo = /^[NRS]$/;

function componentCif(residue: ResidueChemistryView) {
  const { component_id: component, atoms, bonds } = residue;
  if (!id.test(component) || !atoms.length || !bonds.length || !Number.isInteger(residue.component_charge)) {
    throw new Error("Invalid CCD preview component");
  }
  const names = new Set<string>();
  const atomRows = atoms.map((atom, index) => {
    if (!id.test(atom.name) || names.has(atom.name) || !id.test(atom.element) || !stereo.test(atom.stereo) ||
        !Number.isInteger(atom.formal_charge) || atom.xyz_angstrom.length !== 3 || !atom.xyz_angstrom.every(Number.isFinite)) {
      throw new Error("Invalid CCD preview atom");
    }
    names.add(atom.name);
    return [component, atom.name, atom.element, atom.formal_charge, atom.aromatic ? "Y" : "N",
      atom.leaving ? "Y" : "N", atom.stereo, ...atom.xyz_angstrom, index + 1].join(" ");
  });
  const bondRows = bonds.map((bond, index) => {
    if (!names.has(bond.atom_1) || !names.has(bond.atom_2) || bond.atom_1 === bond.atom_2 || !bondOrders.has(bond.order)) {
      throw new Error("Invalid CCD preview bond");
    }
    return [component, bond.atom_1, bond.atom_2, bond.order, bond.aromatic ? "Y" : "N", index + 1].join(" ");
  });

  // Only the ideal Cartesian coordinates supplied by the pinned CCD registry are present.
  // Mol* detects CCD categories in its mmCIF provider and uses their explicit bond table.
  return [
    `data_${component}`,
    `_chem_comp.id ${component}`,
    `_chem_comp.name ${component}`,
    `_chem_comp.pdbx_formal_charge ${residue.component_charge}`,
    "#",
    "loop_",
    "_chem_comp_atom.comp_id",
    "_chem_comp_atom.atom_id",
    "_chem_comp_atom.type_symbol",
    "_chem_comp_atom.charge",
    "_chem_comp_atom.pdbx_aromatic_flag",
    "_chem_comp_atom.pdbx_leaving_atom_flag",
    "_chem_comp_atom.pdbx_stereo_config",
    "_chem_comp_atom.pdbx_model_Cartn_x_ideal",
    "_chem_comp_atom.pdbx_model_Cartn_y_ideal",
    "_chem_comp_atom.pdbx_model_Cartn_z_ideal",
    "_chem_comp_atom.pdbx_ordinal",
    ...atomRows,
    "#",
    "loop_",
    "_chem_comp_bond.comp_id",
    "_chem_comp_bond.atom_id_1",
    "_chem_comp_bond.atom_id_2",
    "_chem_comp_bond.value_order",
    "_chem_comp_bond.pdbx_aromatic_flag",
    "_chem_comp_bond.pdbx_ordinal",
    ...bondRows,
    "#",
    "",
  ].join("\n");
}

function verifyComponent(structure: Structure, residue: ResidueChemistryView) {
  const [unit] = structure.units;
  if (structure.units.length !== 1 || !Unit.isAtomic(unit) || unit.model.sourceData.kind !== "CCD" ||
      unit.elements.length !== residue.atoms.length || unit.bonds.edgeCount !== residue.bonds.length) {
    throw new Error("Mol* component topology disagrees with the CCD record");
  }

  const atoms = new Map(residue.atoms.map((atom) => [atom.name, atom]));
  const parsedIndices = new Map<string, StructureElement.UnitIndex>();
  const location = StructureElement.Location.create(structure, unit);
  const { atom } = StructureProperties;
  let charge = 0;
  for (let index = 0; index < unit.elements.length; index++) {
    location.element = unit.elements[index];
    const name = atom.auth_atom_id(location);
    const source = atoms.get(name);
    const formalCharge = atom.pdbx_formal_charge(location);
    // Comparing Float32 Mol* coordinates to the source JSON permits floating-point roundoff.
    const position = [atom.x(location), atom.y(location), atom.z(location)];
    if (!source || parsedIndices.has(name) || atom.auth_comp_id(location) !== residue.component_id ||
        source.element !== atom.type_symbol(location) || source.formal_charge !== formalCharge ||
        position.some((coordinate, axis) => !Number.isFinite(coordinate) || Math.abs(coordinate - source.xyz_angstrom[axis]) > 1e-5)) {
      throw new Error("Mol* atom disagrees with the CCD record");
    }
    parsedIndices.set(name, index as StructureElement.UnitIndex);
    charge += formalCharge;
  }
  if (charge !== residue.component_charge) throw new Error("Mol* formal charge disagrees with the CCD record");

  const verifiedEdges = new Set<number>();
  for (const bond of residue.bonds) {
    const a = parsedIndices.get(bond.atom_1);
    const b = parsedIndices.get(bond.atom_2);
    if (a == null || b == null) throw new Error("Missing CCD bond endpoint");
    const edge = unit.bonds.getEdgeIndex(a, b);
    const { order, flags } = unit.bonds.edgeProps;
    const expectedFlags = BondType.Flag.Covalent | (bond.aromatic ? BondType.Flag.Aromatic : 0);
    if (edge < 0 || verifiedEdges.has(edge) || order[edge] !== bondOrders.get(bond.order) || flags[edge] !== expectedFlags) {
      throw new Error("Mol* bond order or aromaticity disagrees with the CCD record");
    }
    verifiedEdges.add(edge);
  }
}

export async function createResidueViewer(
  host: HTMLDivElement,
  element: HTMLCanvasElement,
  onContextLoss: (lost: boolean) => void,
  signal: AbortSignal,
) {
  const { plugin, canvas, disconnect } = await initializePreviewContext(host, element, onContextLoss, signal);
  let queue: Promise<void> = Promise.resolve();
  let disposed = false;

  return {
    load(residue: ResidueChemistryView, loadSignal: AbortSignal) {
      const task = queue.then(async () => {
        if (disposed || loadSignal.aborted) return;
        const cif = componentCif(residue);
        await plugin.clear();
        const data = await plugin.builders.data.rawData({ data: cif, label: residue.component_id });
        const builder = plugin.builders.structure;
        const trajectory = await builder.parseTrajectory(data, "mmcif");
        if (disposed || loadSignal.aborted) return;
        if (trajectory.obj?.data.frameCount !== 1) throw new Error("Expected one ideal CCD model");
        const model = await builder.createModel(trajectory);
        const root = await builder.createStructure(model, { name: "model", params: {} });
        if (!root.obj) throw new Error("CCD structure unavailable");
        verifyComponent(root.obj.data, residue);
        const representation = await builder.representation.addRepresentation(root, {
          type: "ball-and-stick",
          typeParams: { ignoreHydrogens: false, multipleBonds: "symmetric", sizeFactor: 0.23 },
          color: "element-symbol",
          colorParams: { carbonColor: { name: "uniform", params: { value: Color(0xaaaaaa) } } },
        });
        if (!representation.obj) throw new Error("CCD representation unavailable");
        if (disposed || loadSignal.aborted) return;
        canvas.commit(true);
        canvas.requestCameraReset({ durationMs: 0 });
      });
      queue = task.catch(() => undefined);
      return task;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      disconnect();
      void queue.then(() => plugin.dispose());
    },
  };
}

export type ResidueViewer = Awaited<ReturnType<typeof createResidueViewer>>;
