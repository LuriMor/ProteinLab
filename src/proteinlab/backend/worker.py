"""Single bounded local runner, separate from the HTTP process."""

import argparse
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from uuid import UUID, uuid4

from pydantic import TypeAdapter
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from proteinlab.backend.artifacts import ArtifactStore, ArtifactUnavailable
from proteinlab.backend.config import Settings
from proteinlab.backend.database import make_engine
from proteinlab.backend.models import AlgorithmVersion, Run, RunResult, RunStatus
from proteinlab.backend.reference_provider import ReferenceProvider, ReferenceProviderError
from proteinlab.backend.reference_store import (
    fail_reference,
    next_reference,
    reference_artifacts,
    reference_for_sequence,
    save_reference,
)
from proteinlab.backend.runs import Runs
from proteinlab.engine.casp.guidance_backup import BACKUP_PENDING
from proteinlab.engine.casp.guidance_inputs import automatic_cache_root
from proteinlab.engine.casp.solver import CaspFusionUnavailable, CaspGuidanceUnavailable
from proteinlab.engine.contracts import (
    ExecutionCancelled,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    ExecutionInterrupted,
    RunProgress,
    RunSnapshot,
    SolverResult,
)
from proteinlab.engine.reference_structure import ReferenceStructure
from proteinlab.engine.registry import INSTALLED_SOLVERS, run_solver
from proteinlab.engine.rosetta_cm import NoTemplateMatch

log = logging.getLogger(__name__)
POLL_INTERVAL = 0.25
BACKUP_RETRY_INTERVAL = 30


class Worker:
    def __init__(self, engine: Engine, runs: Runs) -> None:
        self.engine = engine
        self.runs = runs
        self.token = uuid4()

    @staticmethod
    def finish(
        run: Run,
        status: RunStatus,
        termination: str,
        elapsed_ms: int | None = None,
        failure: str | None = None,
    ) -> None:
        run.status = status
        run.termination = termination
        run.elapsed_ms = elapsed_ms
        run.failure_code = failure
        run.finished_at = datetime.now(UTC)
        run.worker_token = None

    def reconcile(self) -> None:
        # The database session lock proves no other worker currently owns the queue.
        with self.runs.sessions.begin() as session:
            interrupted = session.scalars(
                select(Run).where(Run.status == RunStatus.RUNNING).with_for_update()
            )
            for run in interrupted:
                self.runs.artifacts.discard(run.id)
                if run.cancel_requested:
                    self.finish(run, RunStatus.CANCELLED, "cancelled")
                else:
                    self.finish(run, RunStatus.FAILED, "interrupted", failure="worker_interrupted")

    def claim(self) -> tuple[UUID, RunSnapshot] | None:
        with self.runs.sessions.begin() as session:
            run = session.scalar(
                select(Run)
                .where(Run.status == RunStatus.QUEUED)
                .order_by(Run.created_at, Run.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if run is None:
                return None
            version = session.get(AlgorithmVersion, run.algorithm_version_id)
            if version is None or self.runs.installed(version) is None:
                self.finish(run, RunStatus.FAILED, "unavailable", failure="algorithm_unavailable")
                return None
            run.status = RunStatus.RUNNING
            run.worker_token = self.token
            run.started_at = datetime.now(UTC)
            return run.id, RunSnapshot.model_validate(run.snapshot)

    def owned(self, session: Session, run_id: UUID, *, lock: bool = False) -> Run:
        run = session.get(Run, run_id, with_for_update=lock)
        if run is None or run.status != RunStatus.RUNNING or run.worker_token != self.token:
            raise ExecutionInterrupted("The worker no longer owns this run")
        return run

    def complete(
        self, run_id: UUID, result: SolverResult, elapsed_ms: int, verify_lock: Callable[[], None]
    ) -> None:
        artifacts = [self.runs.artifacts.publish(run_id, value) for value in result.artifacts]
        verify_lock()
        with self.runs.sessions.begin() as session:
            run = self.owned(session, run_id, lock=True)
            if run.cancel_requested:
                raise ExecutionCancelled
            if run.progress is not None and result.evaluations < run.progress["evaluations"]:
                raise ValueError("The solver returned a decreasing evaluation count")
            self.finish(run, RunStatus.COMPLETED, result.termination, elapsed_ms)
            run.evaluations = result.evaluations
            run.result = RunResult(
                representation=result.representation,
                objective=result.objective.model_dump(mode="json") if result.objective else None,
                metrics={
                    name: metric.model_dump(mode="json") for name, metric in result.metrics.items()
                },
                artifacts=artifacts,
            )

    def retrieve_reference(
        self,
        reference_id: UUID,
        sequence: str,
        provider: ReferenceProvider,
        stopping: Event,
        verify_lock: Callable[[], None],
    ) -> None:
        storage = reference_artifacts(self.runs.artifacts)
        try:
            prediction = provider.fetch_interruptibly(sequence, stopping)
        except ReferenceProviderError as error:
            log.warning("AI reference %s failed (%s): %s", reference_id, error.code, error.detail)
            if not stopping.is_set():
                verify_lock()
                with self.runs.sessions.begin() as session:
                    fail_reference(session, reference_id, error.code)
            return
        if prediction is None or stopping.is_set():
            return
        verify_lock()
        try:
            with self.runs.sessions.begin() as session:
                save_reference(session, storage, reference_id, prediction)
        except (ArtifactUnavailable, OSError, ValueError) as error:
            log.warning("Could not store reference %s (%s)", reference_id, type(error).__name__)
            with self.runs.sessions.begin() as session:
                fail_reference(session, reference_id, "artifact_unavailable")

    def terminate(
        self, run_id: UUID, termination: str, failure: str | None, elapsed_ms: int
    ) -> None:
        with self.runs.sessions.begin() as session:
            run = session.get(Run, run_id, with_for_update=True)
            if run is None or run.status == RunStatus.COMPLETED:
                return
            if run.status == RunStatus.RUNNING and run.worker_token == self.token:
                if run.cancel_requested or termination == "cancelled":
                    self.finish(run, RunStatus.CANCELLED, "cancelled", elapsed_ms)
                else:
                    self.finish(run, RunStatus.FAILED, termination, elapsed_ms, failure)
                if run.progress is not None:
                    run.evaluations = run.progress["evaluations"]
            if run.status in (RunStatus.FAILED, RunStatus.CANCELLED):
                self.runs.artifacts.discard(run_id)

    def execute(
        self,
        run_id: UUID,
        snapshot: RunSnapshot,
        stopping: Event,
        verify_lock: Callable[[], None],
    ) -> None:
        started = monotonic()
        last_check = last_write = started - POLL_INTERVAL
        last_stage = None
        evaluations = 0

        def elapsed() -> int:
            return int((monotonic() - started) * 1000)

        def checkpoint() -> None:
            nonlocal last_check
            if stopping.is_set():
                raise ExecutionInterrupted
            if monotonic() - last_check >= POLL_INTERVAL:
                verify_lock()
                with self.runs.sessions() as session:
                    if self.owned(session, run_id).cancel_requested:
                        raise ExecutionCancelled
                last_check = monotonic()

        def publish(progress: RunProgress) -> None:
            nonlocal evaluations, last_write, last_stage
            if progress.evaluations < evaluations:
                raise ValueError("Solver progress evaluations cannot decrease")
            evaluations = progress.evaluations
            if progress.stage == last_stage and monotonic() - last_write < POLL_INTERVAL:
                return
            record = progress.model_copy(update={"elapsed_ms": elapsed()})
            with self.runs.sessions.begin() as session:
                run = self.owned(session, run_id, lock=True)
                if run.cancel_requested:
                    raise ExecutionCancelled
                run.progress = record.model_dump(mode="json")
            last_write = monotonic()
            last_stage = progress.stage

        def predicted_reference(
            sequence: str,
            wait: float,
            check: Callable[[], None],
        ) -> tuple[ReferenceStructure, dict] | None:
            deadline = monotonic() + wait
            while True:
                check()
                with self.runs.sessions() as session:
                    prediction = reference_for_sequence(session, sequence)
                    if prediction is None or prediction.status == "unavailable":
                        return None
                    if prediction.status == "ready":
                        storage = reference_artifacts(self.runs.artifacts)
                        if not prediction.artifacts or not all(
                            storage.verify(item) for item in prediction.artifacts
                        ):
                            return None
                        structure = TypeAdapter(ReferenceStructure).validate_python(
                            prediction.structure
                        )
                        return structure, {
                            **prediction.provenance,
                            "reference_identity": prediction.identity,
                        }
                if (remaining := deadline - monotonic()) <= 0:
                    return None
                stopping.wait(min(remaining, POLL_INTERVAL))

        try:
            result = run_solver(
                self.runs.registry,
                snapshot,
                ExecutionContext(
                    checkpoint=checkpoint,
                    progress=publish,
                    predicted_reference=predicted_reference,
                ),
            )
            self.complete(run_id, result, elapsed(), verify_lock)
        except ExecutionCancelled:
            self.terminate(run_id, "cancelled", None, elapsed())
        except ExecutionInterrupted:
            self.terminate(run_id, "interrupted", "worker_interrupted", elapsed())
        except ExecutionDeadlineExceeded:
            self.terminate(run_id, "budget_exhausted", "wall_budget_exceeded", elapsed())
        except CaspGuidanceUnavailable as error:
            log.warning("Hybrid guidance unavailable for run %s: %s", run_id, error)
            self.terminate(run_id, "failed", "hybrid_guidance_unavailable", elapsed())
        except CaspFusionUnavailable as error:
            log.warning("Fragment fusion unavailable for run %s: %s", run_id, error)
            self.terminate(run_id, "failed", "fragment_fusion_unavailable", elapsed())
        except NoTemplateMatch:
            self.terminate(run_id, "failed", "no_template_match", elapsed())
        except Exception:
            log.exception("Execution failed for run %s", run_id)
            self.terminate(run_id, "failed", "execution_failed", elapsed())

    def run_references(self, stopping: Event, verify_lock: Callable[[], None]) -> None:
        provider = ReferenceProvider()
        next_backup = monotonic()
        while not stopping.is_set():
            verify_lock()
            if monotonic() >= next_backup:
                self.retry_guidance_backup(stopping)
                next_backup = monotonic() + BACKUP_RETRY_INTERVAL
                if stopping.is_set():
                    break
            with self.runs.sessions() as session:
                pending = next_reference(session)
            if pending is None:
                stopping.wait(POLL_INTERVAL)
            else:
                self.retrieve_reference(*pending, provider, stopping, verify_lock)

    @staticmethod
    def retry_guidance_backup(stopping: Event) -> None:
        if not os.getenv("PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT"):
            return
        try:
            if not any(automatic_cache_root().glob(f"*/{BACKUP_PENDING}")):
                return
            command = (
                "import logging\n"
                "from proteinlab.engine.casp.guidance_inputs import retry_pending_backup\n"
                "logging.basicConfig(level=logging.INFO)\n"
                "retry_pending_backup()\n"
            )
            with subprocess.Popen(
                [sys.executable, "-c", command],
                start_new_session=True,
            ) as process:
                while process.poll() is None:
                    if not stopping.wait(POLL_INTERVAL):
                        continue
                    # Stop the mount commands as well as their owning retry process.
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                    break
        except OSError as error:
            log.warning("Hybrid guidance writeback retry unavailable: %s", type(error).__name__)

    def run(self, stopping: Event, ready: Callable[[], None] = lambda: None) -> None:
        # Keep the owning PostgreSQL session checked out for the worker's lifetime.
        with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as lock:
            if not lock.scalar(
                text(
                    "SELECT pg_try_advisory_lock(hashtext('proteinlab.worker'), hashtext(current_schema()))"
                )
            ):
                raise RuntimeError("The local worker is already running for this database schema")

            lock_access = Lock()

            def verify_lock() -> None:
                # The two queues use separate sessions. Only ownership checks share a connection.
                with lock_access:
                    if lock.invalidated:
                        raise RuntimeError("The worker lost its queue lock")
                    lock.execute(text("SELECT 1"))

            try:
                self.reconcile()
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="reference") as executor:
                    references = executor.submit(self.run_references, stopping, verify_lock)
                    try:
                        ready()
                        while not stopping.is_set():
                            if references.done():
                                references.result()
                                break
                            verify_lock()
                            job = self.claim()
                            if job is None:
                                stopping.wait(POLL_INTERVAL)
                            else:
                                self.execute(*job, stopping, verify_lock)
                    finally:
                        stopping.set()
            finally:
                if not lock.invalidated:
                    lock.execute(
                        text(
                            "SELECT pg_advisory_unlock(hashtext('proteinlab.worker'), hashtext(current_schema()))"
                        )
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    stopping = Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stopping.set())
    settings = Settings()
    engine = make_engine(settings)

    def ready() -> None:
        if args.ready_file is not None:
            temporary = args.ready_file.with_suffix(".tmp")
            temporary.write_text(f"{os.getpid()}\n")
            temporary.replace(args.ready_file)
        log.info("ProteinLab worker ready")

    try:
        runs = Runs(engine, INSTALLED_SOLVERS, ArtifactStore(settings.artifact_root))
        Worker(engine, runs).run(stopping, ready)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
