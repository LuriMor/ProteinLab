from collections.abc import Callable
from enum import StrEnum
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")

if TYPE_CHECKING:
    from proteinlab.engine.reference_structure import ReferenceStructure
# JSON consumers must round-trip the exact seed as a browser integer.
MAX_SEED = 2**53 - 1
Seed = Annotated[int, Field(strict=True, ge=0, le=MAX_SEED)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
Version = Annotated[str, StringConstraints(min_length=1, max_length=128)]
PositiveLimit = Annotated[int, Field(strict=True, ge=1, le=2**31 - 1)]
Parameters = dict[str, JsonValue]


def normalize_sequence(sequence: str) -> str:
    letters = "".join(sequence.split())
    invalid = {
        letter for letter in letters if not letter.isascii() or letter.upper() not in RESIDUES
    }
    if not letters or invalid:
        raise ValueError("Use a nonempty sequence of the 20 standard amino acids")
    return letters.upper()


def digest(data: dict) -> str:
    return sha256(
        dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Representation(StrEnum):
    BACKBONE = "backbone"
    COARSE_GRAINED = "coarse_grained"
    ALL_ATOM = "all_atom"


class ArtifactKind(StrEnum):
    STRUCTURE = "structure"
    TRAJECTORY = "trajectory"
    METRICS = "metrics"
    REPORT = "report"


class ExecutionBudget(Contract):
    max_evaluations: PositiveLimit
    max_wall_ms: PositiveLimit


class ScientificVersions(Contract):
    chemistry: Version
    geometry: Version
    score: Version
    datasets: dict[Identifier, Version] = Field(default_factory=dict)


class RunSnapshot(Contract):
    sequence: str
    algorithm_id: Identifier
    implementation_version: Version
    parameter_schema_version: Version
    default_policy_version: Version
    parameters: Parameters
    seed: Seed
    budget: ExecutionBudget
    representation: Representation
    science: ScientificVersions

    @field_validator("sequence")
    @classmethod
    def normalize(cls, value: str) -> str:
        return normalize_sequence(value)

    @field_validator("parameters")
    @classmethod
    def finite_parameters(cls, value: Parameters) -> Parameters:
        digest(value)
        return value

    def identity(self) -> str:
        return digest(self.model_dump(mode="json"))

    def identity_without_seed(self) -> str:
        return digest(self.model_dump(mode="json", exclude={"seed"}))


class RunProgress(Contract):
    stage: Identifier
    stage_version: Version
    step: int = Field(ge=0)
    evaluations: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    current_objective: float | None = None
    best_objective: float | None = None
    objective_units: Version | None = None


class Objective(Contract):
    total: float
    units: Version
    raw_components: dict[str, float]
    weighted_components: dict[str, float]
    raw_units: dict[str, str] = Field(default_factory=dict)


class Metric(Contract):
    method: Identifier
    method_version: Version
    units: Version
    value: JsonValue
    unavailable_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_value(self):
        if (self.value is None) != (self.unavailable_reason is not None):
            raise ValueError("A metric must have a value or a reason it is unavailable")
        digest({"value": self.value})
        return self


class ArtifactOutput(Contract):
    kind: ArtifactKind
    format: Identifier
    schema_version: Version
    content: bytes = Field(min_length=1)


class SolverResult(Contract):
    representation: Representation
    evaluations: int = Field(ge=0)
    termination: Identifier
    objective: Objective | None = None
    metrics: dict[Identifier, Metric] = Field(default_factory=dict)
    artifacts: tuple[ArtifactOutput, ...] = ()


class ExecutionCancelled(Exception):
    """Cancellation observed at a cooperative checkpoint."""


class ExecutionInterrupted(Exception):
    """The owner of an execution requested shutdown."""


class ExecutionDeadlineExceeded(Exception):
    """Execution exceeded the requested wall budget."""


class ExecutionContext:
    """Callbacks supplied by an ordinary Python caller or a worker."""

    def __init__(
        self,
        *,
        checkpoint: Callable[[], None] = lambda: None,
        progress: Callable[[RunProgress], None] = lambda _: None,
        remaining_seconds: Callable[[], float | None] = lambda: None,
        predicted_reference: Callable[
            [str, float, Callable[[], None]], "tuple[ReferenceStructure, dict] | None"
        ] = lambda *_: None,
    ) -> None:
        self.checkpoint = checkpoint
        self._progress = progress
        self._remaining_seconds = remaining_seconds
        self.predicted_reference = predicted_reference

    def remaining_seconds(self) -> float | None:
        """Return the caller's remaining cooperative wall budget if available."""
        return self._remaining_seconds()

    def publish(self, progress: RunProgress) -> None:
        self.checkpoint()
        self._progress(progress)
