export function scoreReduction(initial?: number | null, best?: number | null) {
  if (initial == null || best == null || !Number.isFinite(initial) || !Number.isFinite(best) || initial === 0) return undefined;
  const reduction = (initial - best) / Math.abs(initial) * 100;
  return Number.isFinite(reduction) ? reduction : undefined;
}
