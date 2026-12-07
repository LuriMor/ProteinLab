"""Allocate a bounded bootstrap for assembly from learned pair distributions."""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from proteinlab.engine.casp.anchor_fit import CoordinateAnchors, fit_coordinate_anchors
from proteinlab.engine.casp.cartesian_clearance import repair_cartesian_clearance
from proteinlab.engine.casp.pair_embedding import (
    MAX_ROUNDS,
    assemble,
    torsions_from_local_shape,
    trans_bridge_shape,
)
from proteinlab.engine.casp.pair_geometry import PairGeometryGuide
from proteinlab.engine.casp.pair_relax import TorsionRelax, relax_pair_geometry
from proteinlab.engine.casp.soft_clearance import MAX_SOURCE_RMSD, repair_soft_clearance
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.structural_metrics import kabsch_ca

PAIR_SEED_POLICY = "learned-metric-frame-seed-v1"
PAIR_BRIDGE_POLICY = "learned-metric-bridge-clearance-v1"
PAIR_PROJECTION_REPAIR_POLICY = "learned-metric-cartesian-clearance-v1"
_FIT_CAP = 94
_RELAX_CAP = 100
_MAX_CLEANUP_DRIFT = 2.0
PAIR_SEED_CAP = MAX_ROUNDS + 1 + 2 + _FIT_CAP + _RELAX_CAP


@dataclass(frozen=True, slots=True)
class PairSeed:
    angles: tuple[np.ndarray, ...]
    evaluations: int
    elapsed_ms: int
    provenance: dict
    selection_anchors: CoordinateAnchors | None = None
    selection_wca_ceiling: float | None = None


class _BootstrapTimeout(Exception):
    pass


def build_pair_seed(
    guide: PairGeometryGuide,
    *,
    max_wall_ms: int,
    context: ExecutionContext,
    bridge_rescue: bool = False,
    repair_drifted_projection: bool = False,
) -> PairSeed:
    started = monotonic()
    deadline = started + max_wall_ms / 1000
    provenance = {
        "policy": PAIR_BRIDGE_POLICY if bridge_rescue else PAIR_SEED_POLICY,
        "status": "unusable_frames",
    }
    if repair_drifted_projection:
        provenance["policy"] = PAIR_PROJECTION_REPAIR_POLICY
    evaluations = 0
    starts = ()
    selection_anchors = None
    selection_wca_ceiling = None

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
                anchors = CoordinateAnchors(tuple(range(len(guide.sequence))), local[:, 1])
                fit_context = ExecutionContext(
                    checkpoint=context.checkpoint, remaining_seconds=remaining
                )
                fitted = fit_coordinate_anchors(
                    guide.sequence,
                    projected,
                    anchors,
                    budget=ExecutionBudget(
                        max_evaluations=_FIT_CAP, max_wall_ms=max(1, int(remaining() * 1000))
                    ),
                    context=fit_context,
                )
                evaluations += fitted.evaluations
                provenance["projection_evaluations"] = fitted.evaluations
                if fitted.angles is not None:
                    starts = (fitted.angles,)
                if bridge_rescue and not starts and remaining() >= 9:
                    checkpoint()
                    canonical, _ = relaxer.builder.coordinates(relaxer.builder.extended[None])
                    evaluations += 1
                    try:
                        shape = trans_bridge_shape(local, canonical[0])
                        bridge = torsions_from_local_shape(guide.sequence, shape)
                    except ValueError:
                        provenance["bridge_rescue"] = {"status": "degenerate", "evaluations": 1}
                    else:
                        checkpoint()
                        alternative = fit_coordinate_anchors(
                            guide.sequence,
                            bridge,
                            anchors,
                            budget=ExecutionBudget(
                                max_evaluations=_FIT_CAP,
                                max_wall_ms=max(1, int(remaining() * 1000)),
                            ),
                            context=fit_context,
                            clearance_continuation=True,
                        )
                        evaluations += alternative.evaluations
                        source_rmsd = alternative.best_clear_rmsd_angstrom
                        rescue = {
                            "status": "projection_failed" if source_rmsd is None else "projected",
                            "bridge_evaluations": 1 + alternative.evaluations,
                            "source_rmsd_angstrom": source_rmsd,
                        }
                        provenance["bridge_rescue"] = rescue
                        if (
                            alternative.angles is not None
                            and source_rmsd is not None
                            and source_rmsd <= MAX_SOURCE_RMSD
                        ):
                            repair = repair_soft_clearance(
                                guide,
                                alternative.angles,
                                anchors.coordinates,
                                checkpoint=context.checkpoint,
                                remaining_seconds=remaining,
                            )
                            evaluations += repair.evaluations
                            rescue["repair_evaluations"] = repair.evaluations
                            rescue["repair"] = repair.provenance
                            if repair.angles is not None and (
                                repair.provenance["best_total"] < repair.provenance["initial_total"]
                            ):
                                starts = (repair.angles,)
                                selection_anchors = anchors
                                rescue["status"] = "seeded"
                                rescue["selection"] = "inferred_shape"
                            else:
                                rescue["status"] = "repair_failed"
                if selection_anchors is None and remaining() > 0:
                    cleanup = []
                    relaxed, _, calls = relax_pair_geometry(
                        relaxer,
                        fitted.angles if fitted.angles is not None else projected,
                        _RELAX_CAP,
                        checkpoint=context.checkpoint,
                        remaining_seconds=remaining,
                        on_best=cleanup.append if repair_drifted_projection else None,
                    )
                    evaluations += calls
                    provenance["cleanup_evaluations"] = calls
                    if relaxed is not None and not any(
                        np.array_equal(relaxed, seed) for seed in starts
                    ):
                        starts = (relaxed, *starts)
                    if repair_drifted_projection and cleanup and fitted.angles is not None:
                        ordinary = cleanup[0]
                        alignment = kabsch_ca(ordinary.ca, anchors.coordinates)
                        before = fitted.best_clear_rmsd_angstrom
                        if (
                            alignment is not None
                            and alignment.rmsd_angstrom > _MAX_CLEANUP_DRIFT
                            and before is not None
                            and before <= MAX_SOURCE_RMSD
                        ):
                            repair = repair_cartesian_clearance(
                                guide,
                                fitted.angles,
                                anchors.coordinates,
                                ordinary.wca,
                                context=fit_context,
                            )
                            evaluations += repair.evaluations
                            provenance["projection_repair"] = {
                                **repair.provenance,
                                "evaluations": repair.evaluations,
                                "cleanup_source_rmsd_angstrom": alignment.rmsd_angstrom,
                                "cleanup_wca": ordinary.wca,
                            }
                            if repair.angles is not None:
                                starts = (repair.angles, relaxed)
                                selection_anchors = anchors
                                selection_wca_ceiling = ordinary.wca
                provenance["status"] = "seeded" if starts else "no_clear_projection"
    except _BootstrapTimeout:
        provenance["status"] = "wall_budget"
    except (np.linalg.LinAlgError, ValueError) as exc:
        provenance.update(status="unusable_geometry", detail=str(exc))
    provenance["starts"] = len(starts)
    return PairSeed(
        starts,
        evaluations,
        round((monotonic() - started) * 1000),
        provenance,
        selection_anchors,
        selection_wca_ceiling,
    )
