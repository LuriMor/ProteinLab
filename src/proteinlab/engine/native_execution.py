"""Resource limits and cooperative scheduling for independent native processes."""

import os
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event

from proteinlab.engine.contracts import ExecutionContext, ExecutionInterrupted

_GIB = 1024**3
_CGROUP = Path("/sys/fs/cgroup")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _resource_capacity() -> tuple[int, int | None]:
    affinity = getattr(os, "sched_getaffinity", None)
    cpus = len(affinity(0)) if affinity else (os.cpu_count() or 1)
    available = None
    for line in _read(Path("/proc/meminfo")).splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break

    # Walk ancestor limits too. A leaf can report 'max' under a bounded parent.
    membership = _read(Path("/proc/self/cgroup"))
    relative = next((line[3:] for line in membership.splitlines() if line.startswith("0::")), "")
    current = _CGROUP / relative.lstrip("/")
    for directory in (current, *current.parents):
        if not directory.is_relative_to(_CGROUP):
            break
        quota = _read(directory / "cpu.max").split()
        if len(quota) == 2 and quota[0].isdigit() and quota[1].isdigit() and int(quota[1]):
            cpus = min(cpus, max(1, int(quota[0]) // int(quota[1])))
        limit = _read(directory / "memory.max")
        used = _read(directory / "memory.current")
        if limit.isdigit() and used.isdigit():
            remaining = max(0, int(limit) - int(used))
            available = remaining if available is None else min(available, remaining)
    return max(1, cpus), available


def native_worker_count(tasks: int, memory_per_worker: int, *, default_limit: int) -> int:
    """Bound independent children by the measured default, affinity, quota, and RAM."""
    if min(tasks, memory_per_worker, default_limit) < 1:
        raise ValueError("Native worker limits must be positive")
    override = os.environ.get("PROTEINLAB_NATIVE_WORKERS", str(default_limit))
    try:
        ceiling = int(override)
    except ValueError:
        raise ValueError("PROTEINLAB_NATIVE_WORKERS must be a positive integer") from None
    if ceiling < 1:
        raise ValueError("PROTEINLAB_NATIVE_WORKERS must be a positive integer")
    cpus, available = _resource_capacity()
    by_memory = 1 if available is None else max(1, (available - _GIB) // memory_per_worker)
    return min(tasks, ceiling, cpus, by_memory)


def run_native_tasks[T, R](
    tasks: Iterable[T],
    context: ExecutionContext,
    worker_count: int,
    run: Callable[[T, ExecutionContext], R],
    *,
    progress: Callable[[int], None] | None = None,
) -> list[R]:
    """Wait for cancellable child work and return results in original task order.

    The caller's checkpoints and progress callbacks run only on the coordinator.
    Child callbacks must release their native processes when a checkpoint raises.
    """
    context.checkpoint()
    stop = Event()

    def checkpoint() -> None:
        if stop.is_set():
            raise ExecutionInterrupted

    def execute(task: T) -> R:
        checkpoint()
        return run(task, ExecutionContext(checkpoint=checkpoint))

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="native-fold") as pool:
        futures = [pool.submit(execute, task) for task in tasks]
        try:
            pending = set(futures)
            completed = 0
            while pending:
                context.checkpoint()
                done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                if done:
                    completed += len(done)
                    if progress is not None:
                        progress(completed)
            context.checkpoint()
            return [future.result() for future in futures]
        finally:
            stop.set()
            for future in futures:
                future.cancel()
