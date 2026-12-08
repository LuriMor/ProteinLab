from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import monotonic

from pydantic import BaseModel

from proteinlab.engine.contracts import (
    ArtifactKind,
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Representation,
    RunProgress,
    RunSnapshot,
    ScientificVersions,
    SolverResult,
)


@dataclass(frozen=True)
class InstalledSolver:
    algorithm_id: str
    implementation_version: str
    parameter_schema_version: str
    default_policy_version: str
    science: ScientificVersions
    parameter_model: type[BaseModel]
    representations: tuple[Representation, ...]
    default_representation: Representation
    default_budget: ExecutionBudget
    execute: Callable[[RunSnapshot, ExecutionContext], SolverResult]
    required_artifacts: tuple[ArtifactKind, ...] = (ArtifactKind.STRUCTURE,)
    max_sequence_length: int | None = None
    max_budget: ExecutionBudget | None = None
    min_evaluations: int | None = None
    min_sequence_length: int | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.algorithm_id, self.implementation_version

    def manifest(self) -> dict:
        specification = {
            "parameter_schema_version": self.parameter_schema_version,
            "default_policy_version": self.default_policy_version,
            "science": self.science.model_dump(mode="json"),
            "parameter_schema": self.parameter_model.model_json_schema(),
            "representations": list(self.representations),
            "default_representation": self.default_representation,
            "default_budget": self.default_budget.model_dump(mode="json"),
            "required_artifacts": list(self.required_artifacts),
        }
        if self.max_sequence_length is not None:
            specification["max_sequence_length"] = self.max_sequence_length
        if self.max_budget is not None:
            specification["max_budget"] = self.max_budget.model_dump(mode="json")
        if self.min_evaluations is not None:
            specification["min_evaluations"] = self.min_evaluations
        if self.min_sequence_length is not None:
            specification["min_sequence_length"] = self.min_sequence_length
        return specification

    def check_limits(self, sequence: str, budget: ExecutionBudget) -> None:
        if self.min_evaluations is not None and budget.max_evaluations < self.min_evaluations:
            raise ValueError(f"This solver requires at least {self.min_evaluations} evaluations")
        if self.min_sequence_length is not None and len(sequence) < self.min_sequence_length:
            raise ValueError(f"This solver requires at least {self.min_sequence_length} residues")
        if self.max_sequence_length is not None and len(sequence) > self.max_sequence_length:
            raise ValueError(f"This solver supports at most {self.max_sequence_length} residues")
        if self.max_budget is not None and (
            budget.max_evaluations > self.max_budget.max_evaluations
            or budget.max_wall_ms > self.max_budget.max_wall_ms
        ):
            raise ValueError(
                f"This solver allows at most {self.max_budget.max_evaluations} evaluations "
                f"and {self.max_budget.max_wall_ms} milliseconds"
            )


class SolverRegistry:
    def __init__(self, solvers: Iterable[InstalledSolver] = ()) -> None:
        self._solvers: dict[tuple[str, str], InstalledSolver] = {}
        for solver in solvers:
            if solver.key in self._solvers:
                raise ValueError(f"Duplicate installed solver: {solver.key}")
            if (
                not solver.representations
                or solver.default_representation not in solver.representations
            ):
                raise ValueError(f"Invalid installed solver representation: {solver.key}")
            if solver.parameter_model.model_config.get("extra") != "forbid":
                raise ValueError(f"Installed solver must reject unknown parameters: {solver.key}")
            self._solvers[solver.key] = solver

    def lookup(self, algorithm_id: str, implementation_version: str) -> InstalledSolver | None:
        return self._solvers.get((algorithm_id, implementation_version))


def run_solver(
    registry: SolverRegistry, snapshot: RunSnapshot, context: ExecutionContext | None = None
) -> SolverResult:
    """Execute one trusted, fully resolved snapshot directly from Python."""
    solver = registry.lookup(snapshot.algorithm_id, snapshot.implementation_version)
    if solver is None:
        raise LookupError("The resolved solver version is unavailable")
    solver.check_limits(snapshot.sequence, snapshot.budget)
    parameters = solver.parameter_model.model_validate(snapshot.parameters).model_dump(mode="json")
    if (
        snapshot.science != solver.science
        or snapshot.parameter_schema_version != solver.parameter_schema_version
        or snapshot.default_policy_version != solver.default_policy_version
        or snapshot.representation not in solver.representations
        or parameters != snapshot.parameters
    ):
        raise ValueError("The snapshot does not match the installed solver version")
    caller = context or ExecutionContext()
    deadline = monotonic() + snapshot.budget.max_wall_ms / 1000

    def checkpoint() -> None:
        caller.checkpoint()
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("The execution exceeded its wall budget")

    def publish(progress: RunProgress) -> None:
        if progress.evaluations > snapshot.budget.max_evaluations:
            raise ValueError("The solver exceeded its evaluation budget")
        caller.publish(progress)

    guarded = ExecutionContext(
        checkpoint=checkpoint,
        progress=publish,
        remaining_seconds=lambda: max(0.0, deadline - monotonic()),
        predicted_reference=caller.predicted_reference,
    )
    guarded.checkpoint()
    result = solver.execute(snapshot.model_copy(deep=True), guarded)
    guarded.checkpoint()
    if result.evaluations > snapshot.budget.max_evaluations:
        raise ValueError("The solver exceeded its evaluation budget")
    if result.representation != snapshot.representation:
        raise ValueError("The solver returned an incompatible representation")
    if not set(solver.required_artifacts) <= {artifact.kind for artifact in result.artifacts}:
        raise ValueError("The solver omitted a required artifact")
    return result


def _installed_solvers() -> SolverRegistry:
    from proteinlab.engine.casp.solver import (
        CASP_ANCHORED_VERSION,
        CASP_AUTOMATIC_VERSION,
        CASP_CONSENSUS_VERSION,
        CASP_BRIDGE_VERSION,
        CASP_COMPACT_VERSION,
        CASP_DISTANCE_RANK_VERSION,
        CASP_EMBEDDING_VERSION,
        CASP_GEOMETRY_VERSION,
        CASP_IDS,
        CASP_PARALLEL_VERSION,
        CASP_PREPARED_GUIDANCE_VERSION,
        CASP_REQUIRED_GUIDANCE_VERSION,
        CASP_VERSION,
        CLASSICAL_ID,
        HYBRID_ID,
        installed_casp,
    )
    from proteinlab.engine.energy_data import ScoreDataUnavailable
    from proteinlab.engine.ga_solver import installed_ga
    from proteinlab.engine.hybrid_solver import installed_hybrid
    from proteinlab.engine.quark_native import installed_quark
    from proteinlab.engine.remc_solver import installed_remc
    from proteinlab.engine.rosetta_cm import installed_rosetta_cm
    from proteinlab.engine.rosetta_native import installed_rosetta, rosetta_solver
    from proteinlab.engine.sa_solver import installed_sa

    rosetta = installed_rosetta()
    solvers = () if rosetta is None else (rosetta, rosetta_solver(legacy=True))
    if (rosetta_cm := installed_rosetta_cm()) is not None:
        solvers += (rosetta_cm,)
    if (quark := installed_quark()) is not None:
        solvers += (quark,)
    try:
        solvers += (installed_sa(), installed_ga(), installed_remc())
    except ScoreDataUnavailable:
        return SolverRegistry(solvers)
    solvers += tuple(
        installed_casp(algorithm_id, version=version)
        for algorithm_id in CASP_IDS
        for version in (CASP_VERSION, CASP_PARALLEL_VERSION)
    )
    solvers += (
        installed_casp(HYBRID_ID, version=CASP_ANCHORED_VERSION),
        installed_casp(CLASSICAL_ID, version=CASP_COMPACT_VERSION),
        installed_casp(HYBRID_ID, version=CASP_GEOMETRY_VERSION),
        installed_casp(HYBRID_ID, version=CASP_EMBEDDING_VERSION),
        installed_casp(HYBRID_ID, version=CASP_BRIDGE_VERSION),
        installed_casp(HYBRID_ID, version=CASP_DISTANCE_RANK_VERSION),
        installed_casp(HYBRID_ID, version=CASP_PREPARED_GUIDANCE_VERSION),
        installed_casp(HYBRID_ID, version=CASP_REQUIRED_GUIDANCE_VERSION),
        installed_casp(HYBRID_ID, version=CASP_AUTOMATIC_VERSION),
        installed_casp(HYBRID_ID, version=CASP_CONSENSUS_VERSION),
    )
    try:
        solvers += (installed_hybrid(),)
    except ScoreDataUnavailable:
        pass
    return SolverRegistry(solvers)


INSTALLED_SOLVERS = _installed_solvers()
