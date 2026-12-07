"""Population-based fragment assembly with adaptive exploration and consensus."""

from dataclasses import dataclass
from functools import cache
from math import ceil, log, pi
from time import monotonic
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field

from proteinlab.engine.atomic import AtomicModel, audit_atomic_geometry, load_rotamer_library
from proteinlab.engine.atomic_packing import InitialAtomicPackingUnavailable, pack_atomic
from proteinlab.engine.casp.anchor_fit import (
    ANCHOR_FIT_VERSION,
    CoordinateAnchors,
    SeededAnchors,
    fit_coordinate_anchors,
    project_backbone_anchors,
)
from proteinlab.engine.casp.broad_rank import BROAD_DISTANCE_RANK_POLICY, prepare_rank
from proteinlab.engine.casp.compact import COMPACT_PIVOT_POLICY, TRIALS_PER_PIVOT, CompactPivots
from proteinlab.engine.casp.coordinates import BatchBackbone
from proteinlab.engine.casp.energy import TERMS, BatchEnergy, DistanceRestraint
from proteinlab.engine.casp.inputs import PreparedInput, prepare
from proteinlab.engine.casp.pair_geometry import PairGeometryGuide
from proteinlab.engine.casp.pair_seed import (
    PAIR_BRIDGE_POLICY,
    PAIR_SEED_CAP,
    PAIR_SEED_POLICY,
    build_pair_seed,
)
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.contracts import (
    Contract,
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Objective,
    RunProgress,
    normalize_sequence,
)
from proteinlab.engine.energy import MAX_SCORE_RESIDUES
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.moves import TRANS_PROLINE_PHI, TRANS_PROLINE_PSI
from proteinlab.engine.native_output import read_native_backbone
from proteinlab.engine.ramachandran import category_for
from proteinlab.engine.structural_metrics import kabsch_ca
from proteinlab.engine.structure import export_pdb

if TYPE_CHECKING:
    from proteinlab.engine.backbone_cdl import BackboneCDL
    from proteinlab.research.fragment_metric_packet import PreparedFragmentMetric

SEARCH_VERSION = "casp-fragment-population-v1"
SCORE_VERSION = "casp-reduced-backbone-v1"
SCORE_UNITS = "reduced_score"
ARCHIVE_LIMIT = 24
MOVE_NAMES = ("local", "block", "restart")
TRACE_INTERVALS = 64
MIN_SEQUENCE_LENGTH = 4
MAX_SEQUENCE_LENGTH = 128
MIN_EVALUATIONS = 16
MIN_ANCHOR_EVALUATIONS = 4
CoordinateMethod = Literal["sequential", "prefix-cpu", "prefix-device"]


class CaspConfig(Contract):
    device: Literal["auto", "cpu", "cuda"] = Field(
        default="auto",
        title="Compute device",
        description="Automatic CUDA detection, CPU, or require CUDA.",
    )
    trajectories: int = Field(default=16, strict=True, ge=4, le=32, title="Trajectories")
    adaptive: bool = Field(default=True, title="Adaptive proposals")
    refine: bool = Field(default=True, title="Heavy-atom refinement")


@dataclass(frozen=True, slots=True)
class CaspPoint:
    stage: str
    step: int
    evaluations: int
    elapsed_ms: int
    temperature: float | None
    current_objective: float
    best_objective: float
    accepted: int
    invalid: int


@dataclass(frozen=True, slots=True)
class CaspStatistics:
    device: str
    trajectories: int
    independent_starts: int
    sweeps: int
    proposals: int
    accepted: int
    invalid: int
    exchanges_attempted: int
    exchanges_accepted: int
    move_attempts: dict[str, int]
    move_accepts: dict[str, int]
    initialization_evaluations: int
    coarse_evaluations: int
    atomic_evaluations: int
    retained_candidates: int
    preparation_ms: int
    sampling_ms: int
    selection_ms: int
    refinement_ms: int
    elapsed_ms: int
    peak_cuda_bytes: int | None
    anchor_fit_evaluations: int = 0
    anchor_fit_ms: int = 0
    pair_seed_evaluations: int = 0
    pair_seed_ms: int = 0


@dataclass(frozen=True, slots=True)
class CaspCandidate:
    model: BackboneModel
    total: float
    trajectory: int


@dataclass(frozen=True, slots=True)
class CaspOutcome:
    selected: BackboneModel
    archive: tuple[CaspCandidate, ...]
    refined: AtomicModel | None
    statistics: CaspStatistics
    trace: tuple[CaspPoint, ...]
    initial_objective: Objective
    selected_objective: Objective
    minimum_objective: float
    termination: str
    refinement_status: str
    provenance: dict
    fragment_bootstrap_evaluations: int = 0

    @property
    def evaluations(self) -> int:
        return (
            self.statistics.coarse_evaluations
            + self.statistics.atomic_evaluations
            + self.statistics.anchor_fit_evaluations
            + self.statistics.pair_seed_evaluations
            + self.fragment_bootstrap_evaluations
        )


@dataclass(frozen=True, slots=True)
class _State:
    angles: np.ndarray
    components: np.ndarray
    ca: np.ndarray
    contacts: int
    trajectory: int
    total: float


def _objective(components: np.ndarray) -> Objective:
    values = dict(zip(TERMS, map(float, components), strict=True))
    return Objective(
        total=float(components.sum()),
        units=SCORE_UNITS,
        raw_components=values,
        weighted_components=values,
        raw_units={term: SCORE_UNITS for term in TERMS},
    )


def _aligned_rmsd(first: np.ndarray, second: np.ndarray) -> float:
    x, y = first - first.mean(axis=0), second - second.mean(axis=0)
    covariance = x.T @ y
    singular = np.linalg.svd(covariance, compute_uv=False)
    signed = singular[-1] if np.linalg.det(covariance) >= 0 else -singular[-1]
    squared = np.square(x).sum() + np.square(y).sum() - 2 * (singular[:2].sum() + signed)
    return float(np.sqrt(max(0, squared / len(first))))


class _Archive:
    """Reserve the score minimum and favor survivors with different contact maps."""

    def __init__(
        self,
        size: int,
        anchors: CoordinateAnchors | None = None,
        anchor_wca_ceiling: float | None = None,
    ) -> None:
        self.records: list[_State] = []
        self.first, self.second = np.triu_indices(size, k=3)
        self.anchor_coordinates = anchors.coordinates if anchors is not None else None
        self.anchor_sites = np.asarray(anchors.indices, dtype=np.intp) if anchors else None
        self.anchor_wca_ceiling = anchor_wca_ceiling
        self.anchor_best: tuple[float, float, _State] | None = None

    def offer(
        self,
        angles: np.ndarray,
        components: np.ndarray,
        ca: np.ndarray,
        trajectory: int,
    ) -> bool:
        pairs = ca[self.first] - ca[self.second]
        contact_mask = np.sum(pairs * pairs, axis=1) < 8.0**2
        contacts = int.from_bytes(np.packbits(contact_mask), "little")
        stored_components = components.copy()
        candidate = _State(
            angles.copy(),
            stored_components,
            ca.copy(),
            contacts,
            trajectory,
            total=float(stored_components.sum()),
        )
        if self.anchor_sites is not None and (
            self.anchor_wca_ceiling is None or components[0] <= self.anchor_wca_ceiling
        ):
            match = kabsch_ca(ca[self.anchor_sites], self.anchor_coordinates)
            if match is not None:
                rank = (match.rmsd_angstrom, candidate.total)
                if self.anchor_best is None or rank < self.anchor_best[:2]:
                    self.anchor_best = (*rank, candidate)
        if not self.records:
            self.records.append(candidate)
            return True

        similarity = []
        for incumbent in self.records:
            union = (contacts | incumbent.contacts).bit_count()
            similarity.append((contacts & incumbent.contacts).bit_count() / union if union else 1.0)
        closest = int(np.argmax(similarity))
        near = self.records[closest]
        if similarity[closest] >= 0.85 and _aligned_rmsd(near.ca, ca) < 2.0:
            if candidate.total < near.total:
                self.records[closest] = candidate
            return False
        if len(self.records) < ARCHIVE_LIMIT:
            self.records.append(candidate)
            return True

        # Keep a permanent minimum, then evict the worst score among the near half.
        minimum = min(range(len(self.records)), key=lambda index: self.records[index].total)
        eligible = np.argsort(-np.asarray(similarity), kind="stable")[: ARCHIVE_LIMIT // 2]
        evict = max(
            (index for index in eligible if index != minimum),
            key=lambda index: self.records[index].total,
        )
        if candidate.total < self.records[evict].total or similarity[closest] < 0.35:
            self.records[evict] = candidate
            return True
        return False

    def select(self) -> _State:
        if self.anchor_best is not None:
            return self.anchor_best[2]
        ranked = sorted(self.records, key=lambda record: record.total)
        # Consensus is calculated across independent initializations after score screening.
        # Each trajectory contributes at most one nearest representative.
        eligible = ranked[: max(1, ceil(len(ranked) / 2))]
        support = []
        for candidate in eligible:
            nearest: dict[int, float] = {}
            for peer in eligible:
                if peer.trajectory != candidate.trajectory:
                    distance = _aligned_rmsd(candidate.ca, peer.ca)
                    nearest[peer.trajectory] = min(distance, nearest.get(peer.trajectory, np.inf))
            support.append(float(np.median(list(nearest.values()))) if nearest else np.inf)
        consensus_rank = np.argsort(np.argsort(support, kind="stable"), kind="stable")
        return eligible[min(range(len(eligible)), key=lambda i: (i + consensus_rank[i], i))]

    def retained(self) -> list[_State]:
        ranked = sorted(self.records, key=lambda record: record.total)
        if self.anchor_best is not None:
            selected = self.anchor_best[2]
            if all(item is not selected for item in ranked):
                ranked = sorted(
                    [*ranked[: ARCHIVE_LIMIT - 1], selected], key=lambda item: item.total
                )
        return ranked


class _Proposals:
    def __init__(self, sequence: str, prepared: PreparedInput, builder: BatchBackbone) -> None:
        self.size = len(sequence)
        self.prolines = np.array([i for i, code in enumerate(sequence) if i and code == "P"], int)
        self.base = builder.extended.copy()
        self.base[self.prolines] = (TRANS_PROLINE_PHI, TRANS_PROLINE_PSI)
        self.fragments = prepared.fragments
        self.secondary = prepared.secondary
        self.priors = []
        for i in range(self.size):
            category = category_for(sequence, i, None if i == 0 else pi)
            values = score_data().rama_probabilities[(category.value if category else "general")]
            grid = np.linspace(-pi, pi, len(values), endpoint=False) + pi / len(values)
            self.priors.append((values, grid))

    def mask(self, angles: np.ndarray) -> None:
        angles[self.prolines, 0] = TRANS_PROLINE_PHI
        angles[0, 0] = angles[-1, 1] = 0.0

    def sample_site(self, i: int, rng: np.random.Generator) -> np.ndarray:
        values, grid = self.priors[i]
        index = rng.choice(values.size, p=values.ravel())
        return grid[[index // len(grid), index % len(grid)]]

    def initial(self, index: int, rng: np.random.Generator) -> np.ndarray:
        angles = self.base.copy()
        # Alternate extended, sequence-informed alpha/beta-biased and empirically
        # assembled starts. The canonical extended chain supplies a valid fallback.
        if index % 4 == 1:
            angles[:, :] = np.deg2rad((-65, -45))
        elif index % 4 == 2 and self.secondary is not None:
            helix = np.argmax(self.secondary, axis=1) == 1
            angles[helix] = np.deg2rad((-65, -45))
        elif index:
            for _ in range(max(1, self.size // 6)):
                self.splice(angles, rng)
        self.mask(angles)
        return angles

    def splice(self, angles: np.ndarray, rng: np.random.Generator) -> None:
        if self.fragments:
            fragment = self.fragments[int(rng.integers(len(self.fragments)))]
            angles[fragment.start : fragment.start + len(fragment.angles)] = fragment.angles
        else:
            i = int(rng.integers(self.size))
            angles[i] = self.sample_site(i, rng)

    def propose(
        self,
        state: np.ndarray,
        arm: int,
        rng: np.random.Generator,
        record: _State,
    ) -> np.ndarray:
        result = state.copy()
        if arm == 0:
            i = int(rng.integers(self.size))
            axis = int(rng.integers(2))
            # Redirect terminal or held proline axes to a defined neighbor.
            if axis == 0 and (i == 0 or i in self.prolines):
                axis = 1
            if axis == 1 and i == self.size - 1:
                i -= 1
            result[i, axis] += rng.normal(0, np.deg2rad(25))
        elif arm == 1:
            self.splice(result, rng)
        else:
            width = int(rng.integers(3, self.size + 1))
            start = int(rng.integers(self.size - width + 1))
            result[start : start + width] = record.angles[start : start + width]
            self.splice(result, rng)
        self.mask(result)
        return (result + pi) % (2 * pi) - pi


@cache
def _rotamers():
    return load_rotamer_library()


def fold(
    sequence: str,
    *,
    prepared: PreparedInput | None = None,
    config: CaspConfig | None = None,
    budget: ExecutionBudget,
    seed: int,
    restraints: tuple[DistanceRestraint, ...] = (),
    guide_provenance: dict | None = None,
    context: ExecutionContext | None = None,
    coordinate_method: CoordinateMethod = "sequential",
    anchor_seed: SeededAnchors | None = None,
    compact_pivots: bool = False,
    pair_geometry: PairGeometryGuide | None = None,
    embed_pair_geometry: bool = False,
    bridge_pair_geometry: bool = False,
    rank_broad_distances: bool = False,
    repair_drifted_projection: bool = False,
    targeted_atomic_cleanup: bool = False,
    prepared_fragment_metric: "PreparedFragmentMetric | None" = None,
    fragment_outlier_cdl: "BackboneCDL | None" = None,
    retry_fragment_plane_roll: bool = False,
    fuse_cuda_distances: bool = False,
    fuse_cuda_hbond: bool = False,
) -> CaspOutcome:
    """Fold with no database, HTTP, or user-interface dependency."""
    started = monotonic()
    sequence = normalize_sequence(sequence)
    if not MIN_SEQUENCE_LENGTH <= len(sequence) <= MAX_SEQUENCE_LENGTH:
        raise ValueError("ProteinLab-CASP supports 4 to 128 standard residues")
    if budget.max_evaluations < MIN_EVALUATIONS:
        raise ValueError("ProteinLab-CASP requires at least 16 evaluations")
    if fragment_outlier_cdl is not None and prepared_fragment_metric is None:
        raise ValueError("Peptide-plane outlier priority requires a prepared fragment metric")
    if retry_fragment_plane_roll and prepared_fragment_metric is None:
        raise ValueError("Peptide-plane roll retry requires a prepared fragment metric")
    fragment_bootstrap_cap = 0
    if prepared_fragment_metric is not None:
        from proteinlab.research.fragment_bootstrap import (
            MAX_PLANE_BOOTSTRAP_EVALUATIONS,
            MAX_PLANE_ROLL_RETRY_EVALUATIONS,
        )

        fragment_bootstrap_cap = MAX_PLANE_BOOTSTRAP_EVALUATIONS
        if retry_fragment_plane_roll:
            fragment_bootstrap_cap += MAX_PLANE_ROLL_RETRY_EVALUATIONS

        if prepared_fragment_metric.sequence != sequence:
            raise ValueError("Prepared fragment metric must match the exact target sequence")
        if restraints or anchor_seed is not None or pair_geometry is not None:
            raise ValueError("Prepared fragment metric must be the only geometry input to the fold")
        required = fragment_bootstrap_cap + MIN_ANCHOR_EVALUATIONS + MIN_EVALUATIONS
        if budget.max_evaluations < required:
            raise ValueError("The evaluation budget cannot reserve fragment bootstrap and search")
    config = config or CaspConfig()
    caller = context or ExecutionContext()
    deadline = started + budget.max_wall_ms / 1000

    def remaining() -> float:
        local = deadline - monotonic()
        outer = caller.remaining_seconds()
        return local if outer is None else min(local, outer)

    def elapsed() -> int:
        return round((monotonic() - started) * 1000)

    def checkpoint() -> None:
        caller.checkpoint()
        if remaining() <= 0:
            raise ExecutionDeadlineExceeded("ProteinLab-CASP exceeded its wall budget")

    def publish(stage: str, step: int, evaluations: int, **objectives) -> None:
        checkpoint()
        caller.publish(
            RunProgress(
                stage=stage,
                stage_version=SEARCH_VERSION,
                step=step,
                evaluations=evaluations,
                elapsed_ms=elapsed(),
                **objectives,
            )
        )

    publish("casp_preparation", 0, 0)
    if prepared is None:
        prepared = prepare(
            sequence,
            context=ExecutionContext(checkpoint=checkpoint, remaining_seconds=remaining),
        )
    if prepared.sequence != sequence:
        raise ValueError("Prepared inputs do not match the exact target sequence")
    fragment_evaluations = 0
    fragment_provenance = None
    if prepared_fragment_metric is not None:
        from proteinlab.research.fragment_bootstrap import bootstrap_prepared_fragment_metric

        publish("casp_fragment_bootstrap", 0, 0)
        fragment_started = elapsed()
        try:
            bootstrap = bootstrap_prepared_fragment_metric(
                prepared_fragment_metric,
                context=ExecutionContext(checkpoint=checkpoint, remaining_seconds=remaining),
                outlier_cdl=fragment_outlier_cdl,
                retry_plane_roll=retry_fragment_plane_roll,
            )
        except ModuleNotFoundError as error:
            if error.name != "scipy":
                raise
            raise ValueError(
                "Fragment metric bootstrap requires the fragment-metric extra"
            ) from error
        fragment_evaluations = bootstrap.evaluations
        if fragment_evaluations > fragment_bootstrap_cap:
            raise RuntimeError("Fragment bootstrap exceeded its reserved evaluations")
        publish("casp_fragment_bootstrap", 1, fragment_evaluations)
        if bootstrap.model is None:
            raise ValueError("Fragment metric bootstrap did not find a hard-clear seed")
        rounded = read_native_backbone(
            export_pdb(bootstrap.model, optimized=True).encode(), sequence
        )
        anchor_seed = project_backbone_anchors(
            sequence, rounded, tuple((index, index) for index in range(len(sequence)))
        )
        fragment_provenance = {
            **bootstrap.provenance,
            "packet_sha256": prepared_fragment_metric.packet_sha256,
            "evaluations": fragment_evaluations,
            "elapsed_ms": elapsed() - fragment_started,
        }
    scorer_options = {}
    if fuse_cuda_distances:
        scorer_options["fuse_cuda_distances"] = True
    if fuse_cuda_hbond:
        scorer_options["fuse_cuda_hbond"] = True
    scorer = BatchEnergy(sequence, device=config.device, **scorer_options)
    if coordinate_method == "sequential":
        backbone = BatchBackbone(sequence)
        coordinate_xp = np
    elif coordinate_method in ("prefix-cpu", "prefix-device"):
        coordinate_xp = scorer._xp if coordinate_method == "prefix-device" else np
        backbone = ParallelBackbone(sequence, coordinate_xp)
    else:
        raise ValueError("Unknown CASP backbone coordinate method")
    if pair_geometry is not None and pair_geometry.sequence != sequence:
        raise ValueError("Learned geometry must match the exact target sequence")
    score_geometry = pair_geometry.compile(coordinate_xp) if pair_geometry is not None else None
    generator = _Proposals(sequence, prepared, backbone)
    pivots = CompactPivots(sequence, generator.priors) if compact_pivots else None
    preparation_ms = elapsed()
    anchor_fit = None
    anchor_provenance = None
    remaining_evaluations = budget.max_evaluations - fragment_evaluations
    anchor_cap = min(128, remaining_evaluations // 4, remaining_evaluations - MIN_EVALUATIONS)
    anchor_wall_ms = min(5000, int(remaining() * 250))
    if anchor_seed is not None and anchor_cap >= MIN_ANCHOR_EVALUATIONS and anchor_wall_ms >= 50:
        publish("casp_anchor_fit", 0, fragment_evaluations)
        anchor_fit = fit_coordinate_anchors(
            sequence,
            anchor_seed.angles,
            anchor_seed.anchors,
            budget=ExecutionBudget(max_evaluations=anchor_cap, max_wall_ms=anchor_wall_ms),
            context=ExecutionContext(checkpoint=checkpoint, remaining_seconds=remaining),
        )
        anchor_provenance = {
            "method": ANCHOR_FIT_VERSION,
            "positions": list(anchor_seed.anchors.indices),
            "source_rmsd_before_angstrom": (
                anchor_fit.initial_rmsd_angstrom
                if np.isfinite(anchor_fit.initial_rmsd_angstrom)
                else None
            ),
            "source_rmsd_after_angstrom": anchor_fit.best_clear_rmsd_angstrom,
            "termination": anchor_fit.termination,
        }
    elif anchor_seed is not None:
        anchor_provenance = {"method": ANCHOR_FIT_VERSION, "termination": "insufficient_budget"}
    fitted_angles = anchor_fit.angles if anchor_fit else None
    fit_evaluations = anchor_fit.evaluations if anchor_fit else 0
    if fragment_provenance is not None and fitted_angles is None:
        publish("casp_anchor_fit", 1, fragment_evaluations + fit_evaluations)
        raise ValueError("Fragment metric requires an eligible continuation anchor fit")
    fit_ms = anchor_fit.elapsed_ms if anchor_fit else 0
    pair_seed = None
    pair_seed_provenance = None
    if embed_pair_geometry and pair_geometry is not None and anchor_seed is None:
        seed_wall_ms = min(35_000, int(remaining() * 600))
        if budget.max_evaluations >= 2 * PAIR_SEED_CAP and seed_wall_ms >= 120:
            publish("casp_pair_embedding", 0, fit_evaluations)
            pair_seed = build_pair_seed(
                pair_geometry,
                max_wall_ms=seed_wall_ms,
                context=ExecutionContext(checkpoint=checkpoint, remaining_seconds=remaining),
                bridge_rescue=bridge_pair_geometry,
                repair_drifted_projection=repair_drifted_projection,
            )
            pair_seed_provenance = pair_seed.provenance
        else:
            pair_seed_provenance = {
                "policy": PAIR_BRIDGE_POLICY if bridge_pair_geometry else PAIR_SEED_POLICY,
                "status": "insufficient_budget",
            }
    seed_evaluations = pair_seed.evaluations if pair_seed else 0
    pre_search_evaluations = fit_evaluations + seed_evaluations + fragment_evaluations
    selection_anchors = anchor_seed.anchors if fitted_angles is not None else None
    if pair_seed is not None and pair_seed.selection_anchors is not None:
        selection_anchors = pair_seed.selection_anchors
    archive = _Archive(
        len(sequence), selection_anchors, pair_seed.selection_wca_ceiling if pair_seed else None
    )
    sampling_started = elapsed()
    search_budget = budget.max_evaluations - pre_search_evaluations
    count = min(config.trajectories, max(4, search_budget // 4))
    rngs = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(count + 1)]
    exchange = rngs.pop()
    angles = np.stack([generator.initial(i, rng) for i, rng in enumerate(rngs)])
    if fitted_angles is not None:
        angles[0] = fitted_angles
    if pair_seed and pair_seed.angles:
        angles[: len(pair_seed.angles)] = pair_seed.angles
    attempts = np.zeros(len(MOVE_NAMES), dtype=int)
    successes = np.zeros(len(MOVE_NAMES), dtype=int)
    rewards = np.zeros(len(MOVE_NAMES))
    stagnant = np.zeros(count, dtype=int)
    origins = np.arange(count)
    trace: list[CaspPoint] = []
    exchanges_attempted = exchanges_accepted = 0
    refinement_cap = (
        search_budget // 8 if config.refine and len(sequence) <= MAX_SCORE_RESIDUES else 0
    )
    coarse_limit = search_budget - refinement_cap

    def evaluate(proposal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        xyz, centers = backbone.coordinates(proposal)
        scores = scorer.evaluate(xyz, centers, proposal, restraints)
        if score_geometry is not None:
            shape_scores = score_geometry(xyz)
            if coordinate_xp is not np:
                shape_scores = coordinate_xp.asnumpy(shape_scores)
            scores[:, -1] += shape_scores
        if pivots is not None:
            axes = xyz[:, :, :3]
            if coordinate_xp is not np:
                axes = coordinate_xp.asnumpy(axes)
            return scores, axes[:, :, 1], axes
        alpha_carbons = xyz[:, :, 1]
        if coordinate_xp is not np:
            alpha_carbons = coordinate_xp.asnumpy(alpha_carbons)
        return scores, alpha_carbons, None

    components, ca, pivot_xyz = evaluate(angles)
    total = components.sum(axis=1)
    valid = np.isfinite(total)
    if fragment_provenance is not None and not valid[0]:
        publish("casp_fragment_initialization", 1, pre_search_evaluations + count)
        raise ValueError("Fragment anchor fit was ineligible for CASP sampling")
    if not np.any(valid):
        raise ValueError("No chemically admissible initial CASP backbone")
    for i in np.flatnonzero(valid):
        archive.offer(angles[i], components[i], ca[i], int(i))
    first = int(np.flatnonzero(valid)[0])
    initial = _objective(components[first])
    starts = len(np.unique(angles[valid], axis=0))
    invalid = count - int(valid.sum())
    i_invalid = np.flatnonzero(~valid)
    total[i_invalid] = total[first]
    angles[i_invalid] = angles[first]
    origins[i_invalid] = first
    if pivot_xyz is not None:
        pivot_xyz[i_invalid] = pivot_xyz[first]
    initialization_evaluations = evaluations = count
    sweeps = proposals = accepted = 0
    temperature = max(1.0, float(np.median(np.abs(total[valid] - np.min(total[valid])))))
    ladder = np.geomspace(0.5, 4.0, count)
    next_trace = 0
    trace_stride = max(1, ceil(coarse_limit / TRACE_INTERVALS))
    longest_step = 0.0
    reserve = min(budget.max_wall_ms / 1000 * 0.1, 1.0)

    def record(cold_temperature: float) -> None:
        best = min(state.total for state in archive.records)
        point = CaspPoint(
            "casp_sampling",
            sweeps,
            evaluations + pre_search_evaluations,
            elapsed(),
            cold_temperature,
            float(total[0]),
            best,
            accepted,
            invalid,
        )
        trace.append(point)
        publish(
            point.stage,
            point.step,
            point.evaluations,
            current_objective=point.current_objective,
            best_objective=best,
            objective_units=SCORE_UNITS,
        )

    temperatures = ladder * temperature
    record(float(temperatures[0]))
    while evaluations < coarse_limit and remaining() > reserve + longest_step:
        checkpoint()
        step_started = monotonic()
        width = min(count, coarse_limit - evaluations)
        choices = []
        proposed = []
        cooling = max(0.1, 1.0 - proposals / max(1, coarse_limit - count))
        temperatures = np.maximum(ladder * temperature * cooling, 0.1)
        for i in range(width):
            rng = rngs[i]
            # UCB exploration keeps underused proposal families available. A
            # trajectory that stops improving gets a cross-basin recombination.
            if config.adaptive and stagnant[i] >= 12:
                arm = 2
                stagnant[i] = 0
            elif config.adaptive:
                utility = rewards / np.maximum(attempts, 1)
                uncertainty = np.sqrt(2 * log(2 + proposals) / np.maximum(attempts, 1))
                arm = int(np.argmax(utility + uncertainty + rng.uniform(0, 1e-8, len(MOVE_NAMES))))
            else:
                arm = int(rng.integers(len(MOVE_NAMES)))
            choices.append(arm)
            peer = archive.records[int(rng.integers(len(archive.records)))]
            if arm == 0 and pivots is not None:
                proposed.append(pivots.propose(angles[i], pivot_xyz[i], rng))
            else:
                proposed.append(generator.propose(angles[i], arm, rng, peer))
        new_angles = np.stack(proposed)
        scores, new_ca, new_pivot_xyz = evaluate(new_angles)
        new_total = scores.sum(axis=1)
        evaluations += width
        proposals += width
        sweeps += 1
        for i, arm in enumerate(choices):
            attempts[arm] += 1
            stagnant[i] += 1
            delta = new_total[i] - total[i]
            if not np.isfinite(new_total[i]):
                invalid += 1
                continue
            novel = archive.offer(new_angles[i], scores[i], new_ca[i], int(origins[i]))
            if delta <= 0 or np.log(rngs[i].random()) < -delta / temperatures[i]:
                accepted += 1
                successes[arm] += 1
                rewards[arm] += int(novel or delta < 0)
                if delta < 0:
                    stagnant[i] = 0
                angles[i] = new_angles[i]
                total[i] = new_total[i]
                if pivot_xyz is not None:
                    pivot_xyz[i] = new_pivot_xyz[i]
        if width == count and sweeps % 4 == 0:
            parity = (sweeps // 4 - 1) % 2
            for i in range(parity, count - 1, 2):
                j = i + 1
                exchanges_attempted += 1
                log_ratio = (1 / temperatures[i] - 1 / temperatures[j]) * (total[i] - total[j])
                if np.log(exchange.random()) < log_ratio:
                    exchanges_accepted += 1
                    angles[[i, j]] = angles[[j, i]]
                    total[[i, j]] = total[[j, i]]
                    origins[[i, j]] = origins[[j, i]]
                    stagnant[[i, j]] = stagnant[[j, i]]
                    if pivot_xyz is not None:
                        pivot_xyz[[i, j]] = pivot_xyz[[j, i]]
        if proposals >= next_trace:
            record(float(temperatures[0]))
            next_trace = proposals + trace_stride
        longest_step = max(longest_step, monotonic() - step_started)
    if trace[-1].evaluations != evaluations + pre_search_evaluations:
        record(float(temperatures[0]))
    sampling_ms = elapsed() - sampling_started

    selection_started = elapsed()
    publish("casp_selection", sweeps, evaluations + pre_search_evaluations)
    chosen = archive.select()
    broad_selection = None
    if (
        rank_broad_distances
        and embed_pair_geometry
        and pair_geometry is not None
        and anchor_seed is None
        and archive.anchor_best is None
    ):
        ranker = prepare_rank(pair_geometry)
        if ranker is not None:
            checkpoint()
            records = [chosen, *archive.retained()]
            coordinates, _ = backbone.coordinates(np.stack([record.angles for record in records]))
            if coordinate_xp is not np:
                coordinates = coordinate_xp.asnumpy(coordinates)
            stress = ranker.score(coordinates)
            winner = int(np.argmin(stress))
            chosen = records[winner]
            broad_selection = {
                "policy": BROAD_DISTANCE_RANK_POLICY,
                "edges": len(ranker.first),
                "models": len(records),
                "consensus_stress_angstrom": float(stress[0]),
                "selected_stress_angstrom": float(stress[winner]),
            }
    selected = backbone.model(chosen.angles)
    selection_ms = elapsed() - selection_started
    refinement_started = elapsed()
    atomic_evaluations = 0
    refined = None
    targeted_packing = None
    refinement_status = "disabled" if not config.refine else "length_limit"
    if refinement_cap:
        refinement_status = "wall_budget"
        if remaining() > 2 * reserve + 0.1:
            publish("casp_refinement", 0, evaluations + pre_search_evaluations)
            try:
                packing = pack_atomic(
                    selected,
                    _rotamers(),
                    budget=ExecutionBudget(
                        max_evaluations=refinement_cap,
                        max_wall_ms=max(1, int((remaining() - reserve) * 1000)),
                    ),
                    context=ExecutionContext(
                        checkpoint=checkpoint,
                        remaining_seconds=lambda: max(0.0, remaining() - reserve),
                    ),
                    residue_order="clash_priority",
                    cache_pair_terms=True,
                    targeted_last_step=targeted_atomic_cleanup,
                )
            except InitialAtomicPackingUnavailable as error:
                atomic_evaluations = error.evaluations
                refinement_status = str(error)
            else:
                atomic_evaluations = packing.evaluations
                if targeted_atomic_cleanup:
                    targeted_packing = {
                        "local_placements": packing.targeted_local_placements,
                        "evaluations": packing.targeted_evaluations,
                        "accepted": packing.targeted_accepted,
                    }
                audit = audit_atomic_geometry(packing.best_model, _rotamers())
                refinement_status = (
                    "refined" if audit.hard_sterics.hard_steric_valid else "hard_overlap"
                )
                if refinement_status == "refined":
                    refined = packing.best_model
    refinement_ms = elapsed() - refinement_started
    publish("casp_export", 0, evaluations + atomic_evaluations + pre_search_evaluations)
    candidates = tuple(
        CaspCandidate(backbone.model(state.angles), state.total, state.trajectory)
        for state in archive.retained()
    )
    checkpoint()
    stats = CaspStatistics(
        str(scorer.device),
        count,
        starts,
        sweeps,
        proposals,
        accepted,
        invalid,
        exchanges_attempted,
        exchanges_accepted,
        dict(zip(MOVE_NAMES, map(int, attempts), strict=True)),
        dict(zip(MOVE_NAMES, map(int, successes), strict=True)),
        initialization_evaluations,
        evaluations,
        atomic_evaluations,
        len(candidates),
        preparation_ms,
        sampling_ms,
        selection_ms,
        refinement_ms,
        elapsed(),
        scorer.peak_vram_bytes,
        fit_evaluations,
        fit_ms,
        seed_evaluations,
        pair_seed.elapsed_ms if pair_seed else 0,
    )
    provenance = {
        "preparation": prepared.provenance,
        "guidance": guide_provenance,
        "restraints": len(restraints),
    }
    if fuse_cuda_distances:
        provenance["cuda_indexed_distances"] = scorer.cuda_indexed_distance_provenance
    if fuse_cuda_hbond:
        provenance["cuda_hbond"] = scorer.cuda_hbond_provenance
    if broad_selection is not None:
        provenance["archive_selection"] = broad_selection
    if targeted_packing is not None:
        provenance["targeted_packing"] = targeted_packing
    if fragment_provenance is not None:
        provenance["fragment_bootstrap"] = fragment_provenance
    if coordinate_method != "sequential":
        provenance["coordinate_build"] = {
            "method": coordinate_method,
            "device": "cpu" if coordinate_xp is np else "cuda",
        }
    if anchor_provenance is not None:
        anchor_provenance["selected_source_rmsd_angstrom"] = (
            archive.anchor_best[0] if archive.anchor_best is not None else None
        )
        provenance["anchor_fit"] = anchor_provenance
    if pair_seed_provenance is not None:
        if (
            pair_seed is not None
            and pair_seed.selection_anchors is not None
            and archive.anchor_best is not None
        ):
            repair = pair_seed_provenance.get("projection_repair")
            if repair is None:
                repair = pair_seed_provenance["bridge_rescue"]
            repair["selected_source_rmsd_angstrom"] = archive.anchor_best[0]
        provenance["pair_seed"] = pair_seed_provenance
    if pivots is not None:
        provenance["local_move"] = {
            "method": COMPACT_PIVOT_POLICY,
            "analytical_trials": TRIALS_PER_PIVOT * int(attempts[0]),
        }
    return CaspOutcome(
        selected,
        candidates,
        refined,
        stats,
        tuple(trace),
        initial,
        _objective(chosen.components),
        candidates[0].total,
        "evaluation_budget" if evaluations == coarse_limit else "wall_budget",
        refinement_status,
        provenance,
        fragment_evaluations,
    )
