import type { HybridModelView, RunView } from "../api.generated";

export function isCasp(id: string) {
  return id === "casp-classical" || id === "casp-hybrid";
}

export function caspStageModels(run: RunView): HybridModelView[] | undefined {
  if (!isCasp(run.snapshot.algorithm_id)) return undefined;
  const artifacts = run.result?.artifacts ?? [];
  const backbone = artifacts.find((item) => item.schema_version === "fixed-backbone-pdb-v1");
  const refined = artifacts.find((item) => item.schema_version === "casp-refined-heavy-pdb-v1");
  if (!backbone || !refined) return undefined;
  return [
    { stage: "backbone", representation: "backbone", pdb: backbone,
      mmcif: artifacts.find((item) => item.schema_version === "fixed-backbone-mmcif-v1") ?? null },
    { stage: "refined", representation: "heavy_atom", pdb: refined,
      mmcif: artifacts.find((item) => item.schema_version === "casp-refined-heavy-mmcif-v1") ?? null },
  ];
}
