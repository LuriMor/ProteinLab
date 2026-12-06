"""Allocate a bounded bootstrap for assembly from learned pair distributions."""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from proteinlab.engine.casp.anchor_fit import CoordinateAnchors, fit_coordinate_anchors
from proteinlab.engine.casp.pair_embedding import MAX_ROUNDS, assemble
from proteinlab.engine.casp.pair_geometry import PairGeometryGuide
from proteinlab.engine.casp.pair_relax import TorsionRelax, relax_pair_geometry
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext

PAIR_SEED_POLICY = "learned-metric-frame-seed-v1"
_FIT_CAP = 94
_RELAX_CAP = 100
PAIR_SEED_CAP = MAX_ROUNDS + 1 + 2 + _FIT_CAP + _RELAX_CAP


@dataclass(frozen=True, slots=True)
class PairSeed:
    angles: tuple[np.ndarray, ...]
    evaluations: int
    elapsed_ms: int
    provenance: dict


class _BootstrapTimeout(Exception):
    pass


def build_pair_seed(
    guide: PairGeometryGuide, *, max_wall_ms: int, context: ExecutionContext
) -> PairSeed:
    started = monotonic()
    deadline = started + max_wall_ms / 1000
    provenance = {"policy": PAIR_SEED_POLICY, "status": "unusable_frames"}
    evaluations = 0
    starts = ()

    def remaining() -> float:
        local = deadline - monotonic()
        caller = context.remaining_seconds()
        return local if caller is None else min(local, caller)

    def checkpoint() -> None:
        context.checkpoint()
        if remaining() <= 0:
            raise _BootstrapTimeout

    def charge_stress() -> None:
        nonlocal evaluations
        checkpoint()
        evaluations += 1

    try:
        hands, stress, pairs = assemble(guide, checkpoint, charge_stress)
        provenance.update(embedding_pairs=pairs, stress_initial=stress[0], stress_final=stress[-1])
        if hands:
            relaxer = TorsionRelax(guide)
            score = guide.compile()
            scores = []
            for _, angles, _ in hands:
                checkpoint()
                xyz, _ = relaxer.builder.coordinates(angles[None])
                scores.append(float(score(xyz)[0]))
                evaluations += 1
            provenance["projected_hand_scores"] = [
                {"mirrored": mirror, "learned_score": value if np.isfinite(value) else None}
                for (_, _, mirror), value in zip(hands, scores, strict=True)
            ]
            if np.isfinite(scores).any():
                selected = int(np.argmin(np.where(np.isfinite(scores), scores, np.inf)))
                local, projected, mirror = hands[selected]
                provenance["mirrored"] = mirror
                checkpoint()
                fitted = fit_coordinate_anchors(
                    guide.sequence,
                    projected,
                    CoordinateAnchors(tuple(range(len(guide.sequence))), local[:, 1]),
                    budget=ExecutionBudget(
                        max_evaluations=_FIT_CAP, max_wall_ms=max(1, int(remaining() * 1000))
                    ),
                    context=ExecutionContext(
                        checkpoint=context.checkpoint, remaining_seconds=remaining
                    ),
                )
                evaluations += fitted.evaluations
                provenance["projection_evaluations"] = fitted.evaluations
                if fitted.angles is not None:
                    starts = (fitted.angles,)
                if remaining() > 0:
                    relaxed, _, calls = relax_pair_geometry(
                        relaxer,
                        fitted.angles if fitted.angles is not None else projected,
                        _RELAX_CAP,
                        checkpoint=context.checkpoint,
                        remaining_seconds=remaining,
                    )
                    evaluations += calls
                    provenance["cleanup_evaluations"] = calls
                    if relaxed is not None and not any(
                        np.array_equal(relaxed, seed) for seed in starts
                    ):
                        starts = (relaxed, *starts)
                provenance["status"] = "seeded" if starts else "no_clear_projection"
    except _BootstrapTimeout:
        provenance["status"] = "wall_budget"
    except (np.linalg.LinAlgError, ValueError) as exc:
        provenance.update(status="unusable_geometry", detail=str(exc))
    provenance["starts"] = len(starts)
    return PairSeed(starts, evaluations, round((monotonic() - started) * 1000), provenance)
