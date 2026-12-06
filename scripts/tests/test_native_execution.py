from threading import Barrier, Event, get_ident
from time import sleep

import pytest

from proteinlab.engine import native_execution as execution
from proteinlab.engine.contracts import ExecutionCancelled, ExecutionContext


def test_native_capacity_caps_worker_count(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(execution, "_resource_capacity", lambda: (12, 5 * gib))
    monkeypatch.delenv("PROTEINLAB_NATIVE_WORKERS", raising=False)
    assert execution.native_worker_count(10, gib, default_limit=8) == 4
    monkeypatch.setenv("PROTEINLAB_NATIVE_WORKERS", "2")
    assert execution.native_worker_count(10, gib, default_limit=8) == 2
    monkeypatch.setenv("PROTEINLAB_NATIVE_WORKERS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        execution.native_worker_count(10, gib, default_limit=8)


def test_native_tasks_report_in_coordinator_and_return_input_order():
    barrier = Barrier(2)
    caller = get_ident()
    workers = set()
    completions = []

    def run(value, child_context):
        child_context.checkpoint()
        workers.add(get_ident())
        barrier.wait(timeout=5)
        return value

    def progress(count):
        assert get_ident() == caller
        completions.append(count)

    results = execution.run_native_tasks([7, 3], ExecutionContext(), 2, run, progress=progress)
    assert results == [7, 3]
    assert len(workers) == 2
    assert completions[-1] == 2


def test_cancellation_releases_child_and_prevents_pending_task():
    ready = Event()
    released = Event()
    launched = []

    def run(value, child_context):
        launched.append(value)
        try:
            ready.set()
            while True:
                child_context.checkpoint()
                sleep(0.005)
        finally:
            released.set()

    def checkpoint():
        if ready.is_set():
            raise ExecutionCancelled

    with pytest.raises(ExecutionCancelled):
        execution.run_native_tasks([1, 2], ExecutionContext(checkpoint=checkpoint), 1, run)
    assert released.is_set()
    assert launched == [1]
