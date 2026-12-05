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

    @property
    def key(self) -> tuple[str, str]:
        return self.algorithm_id, self.implementation_version

    def manifest(self) -> dict:
        return {
            "parameter_schema_version": self.parameter_schema_version,
            "default_policy_version": self.default_policy_version,
            "science": self.science.model_dump(mode="json"),
            "parameter_schema": self.parameter_model.model_json_schema(),
            "representations": list(self.representations),
            "default_representation": self.default_representation,
            "default_budget": self.default_budget.model_dump(mode="json"),
            "required_artifacts": list(self.required_artifacts),
        }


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


INSTALLED_SOLVERS = SolverRegistry()


def run_solver(
    registry: SolverRegistry, snapshot: RunSnapshot, context: ExecutionContext | None = None
) -> SolverResult:
    """Execute one trusted, fully resolved snapshot directly from Python."""
    solver = registry.lookup(snapshot.algorithm_id, snapshot.implementation_version)
    if solver is None:
        raise LookupError("The resolved solver version is unavailable")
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

    guarded = ExecutionContext(checkpoint=checkpoint, progress=publish)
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
