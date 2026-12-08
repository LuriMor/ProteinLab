"""Bound the recomputable local cache used by automatic Hybrid preparation."""

import fcntl
import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from time import sleep

from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.scientific_storage import require_scientific_storage

log = logging.getLogger(__name__)
_DEFAULT_MIB = 128
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}")


def _limit() -> int:
    try:
        mib = int(os.getenv("PROTEINLAB_CASP_GENERATED_CACHE_MIB", str(_DEFAULT_MIB)))
        if mib < 0:
            raise ValueError
    except ValueError:
        log.warning("Invalid Hybrid generated cache limit; using %d MiB", _DEFAULT_MIB)
        mib = _DEFAULT_MIB
    return mib * 1024 * 1024


@contextmanager
def _root_lock(root: Path, context: ExecutionContext | None) -> Iterator[None]:
    with (root / ".cache.lock").open("a+b") as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if context is None:
                    raise
                context.checkpoint()
                sleep(0.05)
        yield


def _open_entry(entry: Path) -> int:
    return os.open(entry, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _prune(root: Path) -> None:
    """Evict least recently used entries with no live reader or writer."""
    limit = _limit()
    records = []
    for entry in root.iterdir():
        if not _ENTRY_NAME.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        size = sum(
            path.stat(follow_symlinks=False).st_size
            for path in entry.rglob("*")
            if path.is_file() and not path.is_symlink()
        )
        records.append((entry.stat().st_mtime_ns, size, entry))
    total = sum(size for _, size, _ in records)
    for _, size, entry in sorted(records):
        if size and total <= limit:
            continue
        descriptor = _open_entry(entry)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        else:
            rmtree(entry)
            total -= size
        finally:
            os.close(descriptor)


def _acquire_entry(root: Path, entry: Path, context: ExecutionContext) -> int:
    while True:
        with _root_lock(root, context):
            entry.mkdir(mode=0o700, exist_ok=True)
            candidate = _open_entry(entry)
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(candidate)
            except BaseException:
                os.close(candidate)
                raise
            else:
                return candidate
        context.checkpoint()
        sleep(0.05)


@contextmanager
def generated_cache_entry(
    root: Path, sequence: str, context: ExecutionContext, *, update_recency: bool = True
) -> Iterator[None]:
    """Hold the query directory open through its use, including input preparation."""
    entry = root / sha256(sequence.encode()).hexdigest()
    try:
        require_scientific_storage(root, entry)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = _acquire_entry(root, entry, context)
    except OSError as error:
        log.info("Hybrid cache maintenance unavailable: %s", type(error).__name__)
        yield
        return

    try:
        yield
    finally:
        try:
            if update_recency:
                os.utime(descriptor, None)
        except OSError as error:
            log.info("Could not update Hybrid cache recency: %s", type(error).__name__)
        finally:
            os.close(descriptor)
        try:
            with _root_lock(root, None):
                _prune(root)
        except OSError as error:
            log.info("Hybrid cache cleanup deferred: %s", type(error).__name__)
