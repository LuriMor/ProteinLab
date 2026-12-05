import type { PreviewView } from "../api.generated";
import type { WorkspaceModel } from "./workspace-molstar";

export function previewModel(preview: PreviewView): WorkspaceModel {
  return {
    sequence: preview.sequence,
    representation: preview.representation,
    format: preview.format,
    structureText: preview.pdb,
    residues: preview.residues,
    atomicBonds: preview.atomic_bonds,
  };
}
