"""Build a physically screened seed from an experimental fragment Cα metric."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from time import monotonic

import numpy as np

from proteinlab.engine.backbone_cdl import BackboneCDL
from proteinlab.engine.casp.anchor_fit import (
    AnchorFitResult,
    CoordinateAnchors,
    fit_coordinate_anchors,
)
from proteinlab.engine.casp.energy import BatchEnergy
from proteinlab.engine.casp.pair_embedding import torsions_from_local_shape
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.soft_clearance import MAX_EVALUATIONS as REPAIR_CALLS
from proteinlab.engine.casp.soft_clearance import MAX_SOURCE_RMSD, repair_soft_clearance
from proteinlab.engine.casp.steric import StericTopology
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.structure import validate_geometry
from proteinlab.research.ca_initializer import CAInitializerConfig, initialize_ca_target
from proteinlab.research.continuous_plane_roll import ROLL_VERSION, roll_peptide_planes
from proteinlab.research.fragment_metric import (
    ROUNDS,
    embed_fragment_distances,
    estimate_fragment_distances,
)
from proteinlab.research.fragment_metric_packet import PreparedFragmentMetric
from proteinlab.research.peptide_plane_initializer import (
    MAX_SPAN_BUILDS,
    PeptidePlaneProjectionError,
    PeptidePlaneProposal,
    count_hard_overlaps,
    place_trans_peptide_planes,
)

REGULARIZATION_CALLS = 64
FIT_CALLS = 60
FIT_WALL_MS = 15_000
PHASE_OFFSETS = (0.0, 0.5)
MAX_PLANE_ROLL_RETRY_EVALUATIONS = len(PHASE_OFFSETS) * FIT_CALLS
MAX_PLANE_BOOTSTRAP_EVALUATIONS = (
    ROUNDS
    + 1
    + REGULARIZATION_CALLS
    + 1
    + len(PHASE_OFFSETS) * (MAX_SPAN_BUILDS + 1 + FIT_CALLS)
    + REPAIR_CALLS
    + 2
)
BEAM = CAInitializerConfig(keep_candidates=8)


@dataclass(frozen=True, slots=True)
class RegularizedTrace:
    coordinates: np.ndarray
    costs: tuple[float, ...]
    termination: str


@dataclass(frozen=True, slots=True)
class FragmentBootstrap:
    model: BackboneModel | None
    evaluations: int
    provenance: dict


class _RegularizationLimit(Exception):
    pass


def _norm(rows: np.ndarray) -> np.ndarray:
    return np.maximum(np.linalg.norm(rows, axis=1), 1e-12)


def _regularization_objective(
    flat_coordinates: np.ndarray,
    original: np.ndarray,
    nonadjacent: tuple[np.ndarray, np.ndarray],
) -> tuple[float, np.ndarray]:
    """PULCHRA Eq. 1 with the intact-chain trans geometry policy."""
    coordinates = flat_coordinates.reshape(original.shape)
    gradient = np.zeros_like(coordinates)
    forward = coordinates[1:] - coordinates[:-1]
    distance = _norm(forward)
    adjacent_residual = distance - 3.8
    adjacent_gradient = 2 * adjacent_residual[:, None] * (forward / distance[:, None])
    gradient[1:] += adjacent_gradient
    gradient[:-1] -= adjacent_gradient

    left = -forward[:-1] / distance[:-1, None]
    right = forward[1:] / distance[1:, None]
    cosine = np.clip(np.sum(left * right, axis=1), -1 + 1e-13, 1 - 1e-13)
    angle = np.arccos(cosine)
    angle_residual = angle - np.clip(angle, np.deg2rad(70), np.deg2rad(150))
    sine = np.sqrt(1 - cosine**2)
    left_derivative = (left * cosine[:, None] - right) / (distance[:-1] * sine)[:, None]
    right_derivative = (right * cosine[:, None] - left) / (distance[1:] * sine)[:, None]
    left_gradient = 4.0 * angle_residual[:, None] * left_derivative
    right_gradient = 4.0 * angle_residual[:, None] * right_derivative
    gradient[:-2] += left_gradient
    gradient[1:-1] -= left_gradient + right_gradient
    gradient[2:] += right_gradient

    first, second = nonadjacent
    edges = coordinates[second] - coordinates[first]
    separation = _norm(edges)
    overlap = np.minimum(separation - 4.0, 0.0)
    overlap_gradient = 20.0 * (overlap / separation)[:, None] * edges
    np.add.at(gradient, second, overlap_gradient)
    np.add.at(gradient, first, -overlap_gradient)

    displacement = coordinates - original
    shift = _norm(displacement)
    excess = np.maximum(shift - 0.5, 0.0)
    gradient += (excess / shift)[:, None] * displacement
    cost = (
        adjacent_residual @ adjacent_residual
        + 2.0 * (angle_residual @ angle_residual)
        + 10.0 * (overlap @ overlap)
        + 0.5 * (excess @ excess)
    )
    return float(cost), gradient.ravel()


def regularize_ca_trace(coordinates: np.ndarray, context: ExecutionContext) -> RegularizedTrace:
    """Limit L-BFGS-B to 64 charged objective/gradient evaluations."""
    from scipy.optimize import minimize

    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or len(coordinates) < 4:
        raise ValueError("Expected at least four Cartesian Cα coordinates")
    if not np.isfinite(coordinates).all():
        raise ValueError("Cα coordinates must be finite")
    pairs = np.triu_indices(len(coordinates), 2)
    costs = []
    best_cost = np.inf
    best = coordinates.copy()

    def evaluate(flat):
        nonlocal best, best_cost
        context.checkpoint()
        if len(costs) >= REGULARIZATION_CALLS:
            raise _RegularizationLimit
        cost, gradient = _regularization_objective(flat, coordinates, pairs)
        if not np.isfinite(cost) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite Cα regularization objective")
        costs.append(cost)
        if cost < best_cost:
            best_cost = cost
            best = flat.reshape(coordinates.shape).copy()
        return cost, gradient

    try:
        result = minimize(
            evaluate,
            coordinates.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-10, "maxfun": REGULARIZATION_CALLS},
        )
        termination = str(result.message)
    except _RegularizationLimit:
        termination = "evaluation cap"
    return RegularizedTrace(best, tuple(costs), termination)


def _torsions(model: BackboneModel) -> np.ndarray:
    return np.column_stack(
        (
            [x if x is not None else 0.0 for x in model.torsions.phi],
            [x if x is not None else 0.0 for x in model.torsions.psi],
        )
    )


def _retry_plane_fit(
    sequence: str,
    proposal: PeptidePlaneProposal,
    anchors: CoordinateAnchors,
    stock: AnchorFitResult,
    deadline: float,
    context: ExecutionContext,
) -> tuple[AnchorFitResult, dict]:
    """Keep the stock fit unless a bounded retry restores the close-source envelope."""
    diagnostics = {
        "status": "skipped",
        "stock_rmsd_angstrom": stock.best_clear_rmsd_angstrom,
        "roll_evaluations": 0,
        "fit_evaluations": 0,
    }
    if (
        stock.angles is not None
        and stock.best_clear_rmsd_angstrom is not None
        and stock.best_clear_rmsd_angstrom <= MAX_SOURCE_RMSD
    ):
        return stock, diagnostics

    def remaining_ms() -> int:
        outer = context.remaining_seconds()
        left = deadline - monotonic()
        return int(1000 * (left if outer is None else min(left, outer)))

    if remaining_ms() < 50:
        return stock, {**diagnostics, "status": "wall_budget"}
    rolled = roll_peptide_planes(sequence, proposal.coordinates, context=context, deadline=deadline)
    diagnostics.update(
        roll_evaluations=rolled.evaluations,
        roll_termination=rolled.termination,
        rms_bend_before_deg=rolled.rms_bend_before_deg,
        rms_bend_after_deg=rolled.rms_bend_after_deg,
    )
    budget_ms = remaining_ms()
    if rolled.coordinates is None or budget_ms < 50:
        return replace(stock, evaluations=stock.evaluations + rolled.evaluations), {
            **diagnostics,
            "status": rolled.termination if rolled.coordinates is None else "wall_budget",
        }

    seed = torsions_from_local_shape(sequence, rolled.coordinates)
    trial = fit_coordinate_anchors(
        sequence,
        seed,
        anchors,
        budget=ExecutionBudget(
            max_evaluations=FIT_CALLS - rolled.evaluations, max_wall_ms=budget_ms
        ),
        context=context,
        clearance_continuation=True,
    )
    kept = (
        trial.angles is not None
        and trial.best_clear_rmsd_angstrom is not None
        and trial.best_clear_rmsd_angstrom <= MAX_SOURCE_RMSD
        and (
            stock.best_clear_rmsd_angstrom is None
            or trial.best_clear_rmsd_angstrom < stock.best_clear_rmsd_angstrom
        )
    )
    diagnostics.update(
        status="kept" if kept else "discarded",
        fit_evaluations=trial.evaluations,
        fit_rmsd_angstrom=trial.best_clear_rmsd_angstrom,
        fit_termination=trial.termination,
    )
    return replace(
        trial if kept else stock,
        evaluations=stock.evaluations + rolled.evaluations + trial.evaluations,
    ), diagnostics


def _bootstrap_peptide_planes(
    backbone: ParallelBackbone,
    canonical: BackboneModel,
    anchors: CoordinateAnchors,
    evaluations: int,
    provenance: dict,
    context: ExecutionContext,
    outlier_cdl: BackboneCDL | None = None,
    retry_plane_roll: bool = False,
) -> FragmentBootstrap:
    sequence = canonical.sequence
    topology = StericTopology.from_parameters(score_data().parameters, len(sequence))
    branches = []
    candidates = []
    for offset in PHASE_OFFSETS:
        context.checkpoint()
        remaining = context.remaining_seconds()
        if remaining is not None and remaining <= 0:
            break
        try:
            proposal = place_trans_peptide_planes(
                anchors.coordinates,
                canonical,
                topology,
                phase_offset=offset,
                outlier_cdl=outlier_cdl,
            )
        except PeptidePlaneProjectionError as exc:
            return FragmentBootstrap(
                None,
                evaluations + len(exc.span_errors_angstrom),
                {
                    **provenance,
                    "projection_failure": str(exc),
                    "span_errors_angstrom": exc.span_errors_angstrom,
                    "fit_branches": branches,
                },
            )
        evaluations += len(proposal.span_errors_angstrom) + 1
        remaining = context.remaining_seconds()
        if remaining is not None and remaining <= 0:
            break
        angles = torsions_from_local_shape(sequence, proposal.coordinates)
        deadline = monotonic() + FIT_WALL_MS / 1000
        fit = fit_coordinate_anchors(
            sequence,
            angles,
            anchors,
            budget=ExecutionBudget(max_evaluations=FIT_CALLS, max_wall_ms=FIT_WALL_MS),
            clearance_continuation=True,
            context=context,
        )
        retry = {}
        if retry_plane_roll:
            fit, diagnostics = _retry_plane_fit(sequence, proposal, anchors, fit, deadline, context)
            retry = {"plane_roll_retry": diagnostics}
        evaluations += fit.evaluations
        branches.append(
            {
                "phase_offset": offset,
                **retry,
                "fit_evaluations": fit.evaluations,
                "termination": fit.termination,
                "fitted_source_rmsd_angstrom": fit.best_clear_rmsd_angstrom,
                **{
                    field.name: getattr(proposal, field.name)
                    for field in fields(proposal)
                    if field.name != "coordinates"
                },
            }
        )
        if fit.angles is not None and fit.best_clear_rmsd_angstrom is not None:
            candidates.append((fit.best_clear_rmsd_angstrom, offset, fit.angles))

    selected = model = repair = None
    if candidates:
        _, selected, angles = min(candidates, key=lambda item: item[:2])
        repaired = repair_soft_clearance(
            sequence,
            angles,
            anchors.coordinates,
            checkpoint=context.checkpoint,
            remaining_seconds=context.remaining_seconds,
        )
        # Soft clearance also rebuilds once to validate any initialized fit.
        validation_builds = 1 + int(repaired.provenance["initial_total"] is not None)
        evaluations += repaired.evaluations + validation_builds
        repair = {
            **repaired.provenance,
            "evaluations": repaired.evaluations,
            "validation_builds": validation_builds,
        }
        if repaired.angles is not None and repair["best_total"] < repair["initial_total"]:
            angles = repaired.angles
        candidate = backbone.model(angles)
        if (
            validate_geometry(candidate).valid
            and count_hard_overlaps(candidate.coordinates, topology) == 0
        ):
            model = candidate

    return FragmentBootstrap(
        model,
        evaluations,
        {
            **provenance,
            "fit_branches": branches,
            "selected_phase_offset": selected,
            "repair": repair,
        },
    )


def bootstrap_fragment_metric(
    sequence: str,
    placements: Mapping[str, Mapping[int, tuple[int, int, int]]],
    coordinates: Mapping[str, Mapping[int, np.ndarray]],
    *,
    context: ExecutionContext | None = None,
    joint_peptide_planes: bool = False,
) -> FragmentBootstrap:
    """Reconstruct from the fragment metric, optionally searching joint trans-plane rolls."""
    expected, weights, support, handedness = estimate_fragment_distances(
        len(sequence),
        placements,
        coordinates,
    )
    return _bootstrap_metric(
        sequence,
        expected,
        weights,
        support,
        handedness,
        context=context or ExecutionContext(),
        joint_peptide_planes=joint_peptide_planes,
    )


def bootstrap_prepared_fragment_metric(
    metric: PreparedFragmentMetric,
    *,
    context: ExecutionContext | None = None,
    outlier_cdl: BackboneCDL | None = None,
    retry_plane_roll: bool = False,
) -> FragmentBootstrap:
    """Consume screened donor statistics without revisiting the source fragment bank."""
    return _bootstrap_metric(
        metric.sequence,
        metric.expected,
        metric.weight,
        metric.support,
        metric.signs,
        context=context or ExecutionContext(),
        joint_peptide_planes=True,
        outlier_cdl=outlier_cdl,
        retry_plane_roll=retry_plane_roll,
    )


def _bootstrap_metric(
    sequence: str,
    expected: np.ndarray,
    weights: np.ndarray,
    support: np.ndarray,
    handedness: np.ndarray,
    *,
    context: ExecutionContext,
    joint_peptide_planes: bool,
    outlier_cdl: BackboneCDL | None = None,
    retry_plane_roll: bool = False,
) -> FragmentBootstrap:
    trace, stress, alignment = embed_fragment_distances(expected, weights, handedness)
    regularized = regularize_ca_trace(trace, context)
    anchors = CoordinateAnchors(tuple(range(len(sequence))), regularized.coordinates)
    backbone = ParallelBackbone(sequence)
    initial = backbone.model(backbone.extended)
    if joint_peptide_planes:
        policy = {"policy": "same-donor-fragment-peptide-planes-v1"}
        if outlier_cdl is not None:
            policy = {
                "policy": "same-donor-fragment-peptide-planes-cdl-outliers-v1",
                "outlier_angle_cdl_sha256": outlier_cdl.source_sha256,
            }
        if retry_plane_roll:
            policy["plane_roll_retry"] = ROLL_VERSION
        return _bootstrap_peptide_planes(
            backbone,
            initial,
            anchors,
            len(stress) + len(regularized.costs) + 1,
            {
                **policy,
                "pair_count": int(np.count_nonzero(np.triu(support, 1))),
                "unreflected_handedness_alignment": alignment,
                "metric_initial_stress": stress[0],
                "metric_final_stress": stress[-1],
                "regularization_evaluations": len(regularized.costs),
                "regularization_termination": regularized.termination,
            },
            context,
            outlier_cdl,
            retry_plane_roll,
        )
    candidates = initialize_ca_target(
        initial,
        regularized.coordinates,
        config=BEAM,
        budget=ExecutionBudget(max_evaluations=8, max_wall_ms=15_000),
        context=context,
    )
    evaluations = len(stress) + len(regularized.costs) + 1 + candidates.full_builds
    by_roll = {}
    for candidate in candidates.candidates:
        by_roll.setdefault(candidate.initial_roll, candidate)

    scorer = BatchEnergy(sequence, device="cpu")
    valid = []
    fits = []
    for candidate in by_roll.values():
        fit = fit_coordinate_anchors(
            sequence,
            _torsions(candidate.model),
            anchors,
            budget=ExecutionBudget(max_evaluations=FIT_CALLS, max_wall_ms=15_000),
            clearance_continuation=True,
            context=context,
        )
        diagnostics = {
            "starting_roll": candidate.initial_roll,
            "fitted_source_rmsd_angstrom": fit.best_clear_rmsd_angstrom,
            "fit_evaluations": fit.evaluations,
            "termination": fit.termination,
        }
        evaluations += fit.evaluations
        if fit.angles is not None and fit.best_clear_rmsd_angstrom is not None:
            fitted_coordinates, centers = backbone.coordinates(fit.angles[None])
            total = float(
                scorer.evaluate(fitted_coordinates, centers, fit.angles[None], ())[0].sum()
            )
            evaluations += 1
            if np.isfinite(total):
                diagnostics["stock_score"] = total
                valid.append(
                    (fit.best_clear_rmsd_angstrom, len(fits), fit.angles, fitted_coordinates)
                )
        fits.append(diagnostics)

    selected = model = repair = None
    if valid:
        _, selected, angles, fitted_coordinates = min(valid, key=lambda entry: entry[:2])
        repaired = repair_soft_clearance(
            sequence,
            angles,
            fitted_coordinates[0, :, 1],
            checkpoint=context.checkpoint,
            remaining_seconds=context.remaining_seconds,
        )
        evaluations += repaired.evaluations
        repair = {**repaired.provenance, "evaluations": repaired.evaluations}
        if repaired.angles is not None and repair["best_total"] < repair["initial_total"]:
            angles = repaired.angles
        candidate = backbone.model(angles)
        model = candidate if validate_geometry(candidate).valid else None

    return FragmentBootstrap(
        model,
        evaluations,
        {
            "policy": "same-donor-fragment-metric-v1",
            "pair_count": int(np.count_nonzero(np.triu(support, 1))),
            "unreflected_handedness_alignment": alignment,
            "metric_initial_stress": stress[0],
            "metric_final_stress": stress[-1],
            "regularization_evaluations": len(regularized.costs),
            "regularization_termination": regularized.termination,
            "partial_atom_placements": candidates.partial_atom_placements,
            "fit_branches": fits,
            "selected_fit": selected,
            "repair": repair,
        },
    )
