import logging
from datetime import UTC, datetime
from hashlib import sha256
from secrets import randbelow
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Engine, delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from proteinlab.backend.artifacts import ArtifactStore
from proteinlab.backend.models import (
    Algorithm,
    AlgorithmVersion,
    Artifact,
    Entry,
    EntrySource,
    Run,
    RunResult,
    RunStatus,
)
from proteinlab.backend.reference_store import enqueue_reference
from proteinlab.backend.schemas import (
    ActiveRunView,
    AlgorithmVersionView,
    AlgorithmView,
    ApiProblem,
    EntryCreate,
    EntryPatch,
    EntryView,
    RequestedRun,
    RunView,
    SubmissionView,
    SubmitRun,
    normalize_draft_sequence,
)
from proteinlab.engine.casp.guidance_inputs import guidance_resources_revision
from proteinlab.engine.casp.solver import CASP_AUTOMATIC_VERSION, CASP_IDS
from proteinlab.engine.contracts import MAX_SEED, RunSnapshot
from proteinlab.engine.energy import MAX_SCORE_RESIDUES
from proteinlab.engine.registry import InstalledSolver, SolverRegistry

ACTIVE = (RunStatus.QUEUED, RunStatus.RUNNING)
log = logging.getLogger(__name__)


def hybrid_inputs_current(run: Run, solver: InstalledSolver, guidance: dict) -> bool:
    """A saved fold can only stand in for a run with the current input release."""
    if (
        solver.implementation_version != CASP_AUTOMATIC_VERSION
        or not run.snapshot["parameters"].get("use_pair_geometry", True)
    ):
        return True
    expected = guidance_resources_revision()
    return expected is None or guidance.get("resource_revision") == expected


def sequence_fields(original: str) -> dict:
    sequence = normalize_draft_sequence(original)
    return {
        "original_sequence": original,
        "sequence": sequence,
        "sequence_hash": sha256(sequence.encode("ascii")).hexdigest(),
        "sequence_length": len(sequence),
    }


def missing(resource: str) -> ApiProblem:
    return ApiProblem(404, f"{resource}_not_found", f"The {resource} was not found")


def submission_sequence_limit(algorithm_id: str, solver_limit: int | None) -> int:
    if solver_limit is not None:
        return solver_limit
    if algorithm_id in CASP_IDS:
        return 128
    return MAX_SCORE_RESIDUES


class Runs:
    def __init__(self, engine: Engine, registry: SolverRegistry, artifacts: ArtifactStore) -> None:
        self.sessions = sessionmaker(engine, expire_on_commit=False)
        self.registry = registry
        self.artifacts = artifacts

    def installed(self, version: AlgorithmVersion) -> InstalledSolver | None:
        solver = self.registry.lookup(version.algorithm_id, version.version)
        if version.enabled and solver is not None and solver.manifest() == version.specification:
            return solver
        return None

    def algorithms(self) -> list[AlgorithmView]:
        with self.sessions() as session:
            catalogue = []
            for algorithm in session.scalars(select(Algorithm).order_by(Algorithm.id)):
                versions = [
                    AlgorithmVersionView(
                        version=version.version,
                        enabled=version.enabled,
                        available=self.installed(version) is not None,
                        specification=version.specification,
                    )
                    for version in algorithm.versions
                ]
                active_spec = next(
                    (version.specification for version in versions if version.available), {}
                )
                catalogue.append(
                    AlgorithmView(
                        id=algorithm.id,
                        name=algorithm.name,
                        family=algorithm.family,
                        available=any(version.available for version in versions),
                        versions=versions,
                        max_submission_sequence_length=submission_sequence_limit(
                            algorithm.id, active_spec.get("max_sequence_length")
                        ),
                    )
                )
            return catalogue

    @staticmethod
    def ensure_entry(session: Session, entry_id: UUID, data: EntryCreate) -> None:
        session.execute(
            insert(Entry)
            .values(
                id=entry_id,
                source=EntrySource.USER,
                title=data.title,
                **sequence_fields(data.sequence),
            )
            .on_conflict_do_nothing(index_elements=[Entry.id])
        )

    def create_entry(self, entry_id: UUID, data: EntryCreate) -> EntryView:
        with self.sessions.begin() as session:
            self.ensure_entry(session, entry_id, data)
            entry = session.get(Entry, entry_id)
            if (
                entry.source != EntrySource.USER
                or entry.original_sequence != data.sequence
                or entry.title != data.title
            ):
                raise ApiProblem(409, "entry_exists", "This entry already has different contents")
            return EntryView.model_validate(entry)

    def entry(self, entry_id: UUID) -> EntryView:
        with self.sessions() as session:
            entry = session.get(Entry, entry_id)
            if entry is None:
                raise missing("entry")
            return EntryView.model_validate(entry)

    def entries(
        self, source: EntrySource, limit: int, offset: int, search: str | None = None
    ) -> list[EntryView]:
        query = select(Entry).where(Entry.source == source)
        if search:
            query = query.where(Entry.title.icontains(search, autoescape=True))
        with self.sessions() as session:
            rows = session.scalars(
                query.order_by(Entry.updated_at.desc(), Entry.id).limit(limit).offset(offset)
            )
            return [EntryView.model_validate(entry) for entry in rows]

    def update_entry(self, entry_id: UUID, patch: EntryPatch) -> EntryView:
        with self.sessions.begin() as session:
            entry = session.get(Entry, entry_id, with_for_update=True)
            if entry is None:
                raise missing("entry")
            if entry.source != EntrySource.USER:
                raise ApiProblem(409, "read_only_example", "Example entries are read-only")
            if patch.title is not None:
                entry.title = patch.title
            if patch.sequence is not None:
                for field, value in sequence_fields(patch.sequence).items():
                    setattr(entry, field, value)
            session.flush()
            session.refresh(entry)
            return EntryView.model_validate(entry)

    def delete_entry(self, entry_id: UUID) -> None:
        with self.sessions.begin() as session:
            entry = session.get(Entry, entry_id, with_for_update=True)
            if entry is None:
                raise missing("entry")
            if entry.source != EntrySource.USER:
                raise ApiProblem(409, "read_only_example", "Example entries are read-only")
            runs = session.execute(
                select(Run.id, Run.status).where(Run.entry_id == entry_id).with_for_update()
            ).all()
            if any(run.status in ACTIVE for run in runs):
                raise ApiProblem(
                    409,
                    "entry_has_active_runs",
                    "Cancel or finish the active runs before deleting this project",
                )
            run_ids = select(Run.id).where(Run.entry_id == entry_id)
            session.execute(delete(Artifact).where(Artifact.run_id.in_(run_ids)))
            session.execute(delete(RunResult).where(RunResult.run_id.in_(run_ids)))
            session.execute(delete(Run).where(Run.entry_id == entry_id))
            session.delete(entry)

        for run in runs:
            try:
                self.artifacts.discard(run.id)
            except OSError:
                log.warning("Could not remove files for deleted run %s", run.id)

    def pending_version(
        self, session: Session, request: SubmitRun
    ) -> tuple[AlgorithmVersion, InstalledSolver]:
        if session.scalar(select(Algorithm.id).where(Algorithm.id == request.algorithm_id)) is None:
            raise missing("algorithm")
        query = select(AlgorithmVersion).where(
            AlgorithmVersion.algorithm_id == request.algorithm_id, AlgorithmVersion.enabled
        )
        if request.implementation_version is not None:
            query = query.where(AlgorithmVersion.version == request.implementation_version)
        version = session.scalar(query)
        installed = self.installed(version) if version is not None else None
        if installed is None:
            raise ApiProblem(409, "algorithm_unavailable", "This solver version is unavailable")
        return version, installed

    def submit(self, request: SubmitRun) -> SubmissionView:
        with self.sessions.begin() as session:
            version, solver = self.pending_version(session, request)
            if request.new_entry is not None:
                self.ensure_entry(session, request.entry_id, request.new_entry)
            # All submissions for this local entry serialize here, including initial seed resolution.
            entry = session.get(Entry, request.entry_id, with_for_update=True)
            if entry is None:
                raise missing("entry")
            if request.new_entry is not None and (
                entry.source != EntrySource.USER
                or entry.sequence != normalize_draft_sequence(request.new_entry.sequence)
            ):
                raise ApiProblem(409, "entry_exists", "This entry already has a different sequence")
            if not entry.sequence:
                raise ApiProblem(
                    422, "invalid_sequence", "Enter at least one residue before folding"
                )
            try:
                parameters = solver.parameter_model.model_validate(request.parameters).model_dump(
                    mode="json"
                )
                snapshot = RunSnapshot(
                    sequence=entry.sequence,
                    algorithm_id=solver.algorithm_id,
                    implementation_version=solver.implementation_version,
                    parameter_schema_version=solver.parameter_schema_version,
                    default_policy_version=solver.default_policy_version,
                    parameters=parameters,
                    seed=request.seed if request.seed is not None else 0,
                    budget=request.budget or solver.default_budget,
                    representation=request.representation or solver.default_representation,
                    science=solver.science,
                )
            except ValidationError:
                raise ApiProblem(
                    422, "invalid_parameters", "The solver parameters are invalid"
                ) from None
            if snapshot.representation not in solver.representations:
                raise ApiProblem(
                    422, "invalid_representation", "The solver does not support this representation"
                )
            try:
                solver.check_limits(snapshot.sequence, snapshot.budget)
            except ValueError as error:
                raise ApiProblem(422, "solver_limit_exceeded", str(error)) from None
            configuration = snapshot.identity_without_seed()
            candidates = select(Run).where(
                Run.entry_id == entry.id,
                Run.configuration_key == configuration,
            )
            if request.seed is None:
                implicit = session.scalar(
                    candidates.where(Run.implicit_seed).order_by(Run.created_at, Run.id).limit(1)
                )
                seed = (
                    implicit.snapshot["seed"] if implicit is not None else randbelow(MAX_SEED + 1)
                )
                snapshot = snapshot.model_copy(update={"seed": seed})
            fingerprint = snapshot.identity()
            matches = list(
                session.scalars(
                    candidates.where(Run.fingerprint == fingerprint)
                    .order_by(Run.created_at.desc(), Run.id)
                    .with_for_update(of=Run)
                )
            )
            enqueue_reference(session, snapshot.sequence)
            for run in matches:
                if run.status in ACTIVE:
                    return SubmissionView(run=RunView.model_validate(run), disposition="shared")
            for run in matches:
                if run.result is not None:
                    guidance = run.result.metrics.get("guidance_inputs", {}).get("value") or {}
                    geometry = guidance.get("geometry") or {}
                    if geometry.get("retryable") is True or not hybrid_inputs_current(
                        run, solver, guidance
                    ):
                        continue
                if (
                    run.status == RunStatus.COMPLETED
                    and run.result is not None
                    and set(solver.required_artifacts)
                    <= {item.kind for item in run.result.artifacts}
                    and all(self.artifacts.verify(item) for item in run.result.artifacts)
                ):
                    return SubmissionView(run=RunView.model_validate(run), disposition="reused")
            sequence_limit = submission_sequence_limit(
                solver.algorithm_id, solver.max_sequence_length
            )
            if len(entry.sequence) > sequence_limit:
                raise ApiProblem(
                    422,
                    "sequence_limit",
                    f"New folding runs accept up to {sequence_limit} residues",
                )
            run = Run(
                entry_id=entry.id,
                algorithm_version_id=version.id,
                configuration_key=configuration,
                fingerprint=fingerprint,
                implicit_seed=request.seed is None,
                snapshot=snapshot.model_dump(mode="json"),
                requested=RequestedRun.model_validate(
                    request.model_dump(exclude={"entry_id", "new_entry"})
                ).model_dump(mode="json"),
                status=RunStatus.QUEUED,
            )
            session.add(run)
            session.flush()
            return SubmissionView(run=RunView.model_validate(run), disposition="created")

    def get(self, run_id: UUID) -> RunView:
        with self.sessions() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise missing("run")
            return RunView.model_validate(run)

    def history(self, entry_id: UUID, limit: int, offset: int) -> list[RunView]:
        with self.sessions() as session:
            if session.get(Entry, entry_id) is None:
                raise missing("entry")
            rows = session.scalars(
                select(Run)
                .where(Run.entry_id == entry_id)
                .order_by(Run.created_at.desc(), Run.id)
                .limit(limit)
                .offset(offset)
            )
            return [RunView.model_validate(run) for run in rows]

    def active(self, search: str | None = None) -> list[ActiveRunView]:
        query = (
            select(Run.id, Run.status, Run.cancel_requested, Entry, Algorithm.name)
            .select_from(Run)
            .join(Entry, Entry.id == Run.entry_id)
            .join(AlgorithmVersion, AlgorithmVersion.id == Run.algorithm_version_id)
            .join(Algorithm, Algorithm.id == AlgorithmVersion.algorithm_id)
            .where(Run.status.in_(ACTIVE))
            .order_by((Run.status == RunStatus.RUNNING).desc(), Run.created_at.desc(), Run.id)
        )
        if search:
            query = query.where(Entry.title.icontains(search, autoescape=True))
        with self.sessions() as session:
            return [
                ActiveRunView(
                    id=run_id,
                    entry=EntryView.model_validate(entry),
                    algorithm_name=algorithm_name,
                    status=status,
                    cancel_requested=cancel_requested,
                )
                for run_id, status, cancel_requested, entry, algorithm_name in session.execute(
                    query
                )
            ]

    def cancel(self, run_id: UUID) -> RunView:
        with self.sessions.begin() as session:
            run = session.get(Run, run_id, with_for_update=True)
            if run is None:
                raise missing("run")
            if run.status == RunStatus.QUEUED:
                run.status = RunStatus.CANCELLED
                run.finished_at = datetime.now(UTC)
                run.termination = "cancelled"
            elif run.status == RunStatus.RUNNING:
                run.cancel_requested = True
            return RunView.model_validate(run)
