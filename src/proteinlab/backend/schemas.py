from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from proteinlab.backend.models import AlgorithmFamily, EntrySource, RunStatus
from proteinlab.engine.contracts import (
    ArtifactKind,
    ExecutionBudget,
    Identifier,
    Metric,
    Objective,
    Parameters,
    Representation,
    RunProgress,
    RunSnapshot,
    Seed,
    Version,
    digest,
    normalize_sequence,
)

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EntryCreate(RequestModel):
    title: Title
    sequence: str

    @field_validator("sequence")
    @classmethod
    def check_sequence(cls, value: str) -> str:
        normalize_sequence(value)
        return value


class EntryPatch(RequestModel):
    title: Title | None = None
    sequence: str | None = None

    @model_validator(mode="after")
    def check_update(self):
        changes = self.model_dump(exclude_unset=True)
        if not changes or any(value is None for value in changes.values()):
            raise ValueError("Supply at least one non-null entry field")
        if self.sequence is not None:
            normalize_sequence(self.sequence)
        return self


class EntryView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    source: EntrySource
    title: str
    original_sequence: str
    sequence: str
    sequence_hash: str
    sequence_length: int
    provenance: Parameters | None
    created_at: datetime
    updated_at: datetime


class AlgorithmVersionView(BaseModel):
    version: Version
    enabled: bool
    available: bool
    specification: Parameters


class AlgorithmView(BaseModel):
    id: Identifier
    name: str
    family: AlgorithmFamily
    available: bool
    versions: list[AlgorithmVersionView]


class RequestedRun(RequestModel):
    algorithm_id: Identifier
    implementation_version: Version | None = None
    parameters: Parameters = Field(default_factory=dict)
    seed: Seed | None = None
    budget: ExecutionBudget | None = None
    representation: Representation | None = None

    @field_validator("parameters")
    @classmethod
    def finite_parameters(cls, value: Parameters) -> Parameters:
        digest(value)
        return value


class SubmitRun(RequestedRun):
    entry_id: UUID
    new_entry: EntryCreate | None = None


class ArtifactView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    kind: ArtifactKind
    format: str
    schema_version: Version
    sha256: str
    size_bytes: int


class ResultView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    representation: Representation
    objective: Objective | None
    metrics: dict[Identifier, Metric]
    created_at: datetime
    artifacts: list[ArtifactView]


class RunView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    entry_id: UUID
    snapshot: RunSnapshot
    requested: RequestedRun
    fingerprint: str
    status: RunStatus
    cancel_requested: bool
    progress: RunProgress | None
    failure_code: str | None
    termination: str | None
    evaluations: int | None
    elapsed_ms: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: ResultView | None


class SubmissionView(BaseModel):
    run: RunView
    disposition: Literal["created", "shared", "reused"]


class ErrorDetail(BaseModel):
    code: str
    details: list[str] = Field(default_factory=list)


class Envelope[T](BaseModel):
    success: bool
    message: str
    data: T | None
    error: ErrorDetail | None

    @model_validator(mode="after")
    def validate_outcome(self):
        if self.success != (self.error is None) or (not self.success and self.data is not None):
            raise ValueError("A response must contain either success data or an error")
        return self


class ApiProblem(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message
