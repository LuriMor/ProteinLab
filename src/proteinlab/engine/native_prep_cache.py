"""Content-addressed, validated native preparation files on the scientific volume.

Writers serialize per identity; publication is an atomic directory rename. A
cancelled producer cannot expose an incomplete entry. Every reader verifies all
bytes before using private copies (never hardlinks to shared cached data).
"""

import json
from collections.abc import Callable
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.scientific_storage import SCIENTIFIC_MOUNT, require_scientific_storage

CACHE_VERSION = "native-preparation-v1"


@lru_cache(maxsize=65536)
def _digest(path: Path, stamp: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(path: Path) -> str:
    """Hash actual dependencies; changed inode/ctime/mtime/size forces a rehash."""
    info = path.stat()
    return _digest(
        path.resolve(),
        (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        ),
    )


def tree_fingerprint(path: Path, context: ExecutionContext) -> str:
    entries = []
    for index, item in enumerate(sorted(path.rglob("*"))):
        if index % 256 == 0:
            context.checkpoint()
        if item.is_file():
            entries.append((str(item.relative_to(path)), fingerprint(item)))
    return sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def _locked(path: Path, context: ExecutionContext):
    # Keep the lock inode permanently: unlinking locks permits split-lock writers.
    with path.open("a+b") as stream:
        while True:
            context.checkpoint()
            try:
                flock(stream, LOCK_EX | LOCK_NB)
                break
            except BlockingIOError:
                sleep(0.05)
        try:
            yield
        finally:
            flock(stream, LOCK_UN)


def cached_preparation(
    namespace: str,
    identity: dict,
    work: Path,
    files: tuple[str, ...],
    produce: Callable[[], int],
    validate: Callable[[Path], None],
    context: ExecutionContext,
) -> int:
    """Return actual elapsed milliseconds, including lookup/wait/validation."""
    started = monotonic()
    encoded = json.dumps({"version": CACHE_VERSION, **identity}, sort_keys=True).encode()
    key = sha256(encoded).hexdigest()
    cache = SCIENTIFIC_MOUNT / ".local/native-preparation-cache" / CACHE_VERSION / namespace
    require_scientific_storage(cache, work)
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    target = cache / key
    with _locked(cache / f"{key}.lock", context):
        context.checkpoint()
        valid = False
        if target.is_dir() and not target.is_symlink():
            try:
                manifest_path = target / "manifest.json"
                if manifest_path.is_symlink():
                    raise ValueError("Symlink cache manifest")
                manifest = json.loads(manifest_path.read_bytes())
                if manifest["identity"] != json.loads(encoded):
                    raise ValueError("Cache identity mismatch")
                if set(manifest["files"]) != set(files):
                    raise ValueError("Cache file set mismatch")
                for name in files:
                    context.checkpoint()
                    path = target / name
                    if path.is_symlink() or not path.is_file():
                        raise ValueError("Cache artifact is not a regular file")
                    # Do not memoize reader hashes: every reuse verifies artifact bytes.
                    with path.open("rb") as stream:
                        actual = file_digest(stream, "sha256").hexdigest()
                    if actual != manifest["files"][name]:
                        raise ValueError("Cache artifact checksum mismatch")
                validate(target)
                valid = True
            except (OSError, ValueError, KeyError, TypeError):
                valid = False
        if valid:
            for name in files:
                copyfile(target / name, work / name)
            validate(work)
        else:
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.exists():
                rmtree(target)
            produce()
            context.checkpoint()
            validate(work)
            with TemporaryDirectory(prefix=f".{key}-", dir=cache) as directory:
                staged = Path(directory) / "entry"
                staged.mkdir(mode=0o700)
                hashes = {}
                for name in files:
                    context.checkpoint()
                    copyfile(work / name, staged / name)
                    hashes[name] = fingerprint(staged / name)
                (staged / "manifest.json").write_text(
                    json.dumps(
                        {
                            "identity": json.loads(encoded),
                            "files": hashes,
                        },
                        sort_keys=True,
                    ),
                    encoding="ascii",
                )
                context.checkpoint()
                staged.rename(target)
    return round((monotonic() - started) * 1000)
