import type { HybridModelView, HybridStageView } from "../api.generated";

export const modelStages: Record<HybridModelView["stage"], string> = {
  initial: "Initial backbone",
  ga: "GA candidate",
  remc: "REMC candidate",
  backbone: "Optimized backbone",
  reconstructed: "Reconstructed heavy atoms",
  refined: "Refined heavy atoms",
};

export const searchStages: Record<HybridStageView["stage"], string> = {
  ga: "Genetic algorithm",
  remc: "Replica exchange",
  sa: "Simulated annealing",
  atomic_packing: "Heavy-atom packing",
};

export function isModelStage(value: string | null): value is HybridModelView["stage"] {
  return value !== null && Object.hasOwn(modelStages, value);
}
