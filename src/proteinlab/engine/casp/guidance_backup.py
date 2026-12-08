"""Portable CASP guidance backups on an explicitly configured private mount."""

import json
import logging
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from proteinlab.engine.casp.alignment_cache import MAX_ALIGNMENT_BYTES
from proteinlab.engine.casp.alignment_search import search_receipt_current, search_release
from proteinlab.engine.casp.pair_geometry import MAX_PACKET_BYTES, TRROSETTA_MODEL_SHA256
from proteinlab.engine.casp.pair_geometry_cache import register_pair_geometry
from proteinlab.engine.casp.pair_inference import load_alignment
from proteinlab.engine.contracts import ExecutionContext

log = logging.getLogger(__name__)
_LIMITS = {
    "alignment.a3m": MAX_ALIGNMENT_BYTES,
    "distributions.npz": MAX_PACKET_BYTES,
    "prediction.json": 65536,
    "search.json": 65536,
}
_MAX_BUNDLE_BYTES = sum(_LIMITS.values()) + 4096
_FOLD_RESERVE_SECONDS = 12.0
_READ_SECONDS = 15.0
_PUBLISH_SECONDS = 25.0
BACKUP_PENDING = "backup-pending"


def _transfer_deadline(context: ExecutionContext | None, ceiling: float) -> float:
    remaining = context.remaining_seconds() if context is not None else None
    allowance = ceiling if remaining is None else min(ceiling, remaining - _FOLD_RESERVE_SECONDS)
    return monotonic() + allowance


def _time_left(deadline: float, phase_limit: float) -> float:
    remaining = min(deadline - monotonic(), phase_limit)
    if remaining <= 0:
        raise TimeoutError("Hybrid backup transfer window elapsed")
    return remaining


def defer_backup(cache: Path, sequence: str) -> None:
    if os.getenv("PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT"):
        try:
            (cache / BACKUP_PENDING).write_text(sequence, encoding="ascii")
        except OSError:
            log.info("Could not mark Hybrid writeback for retry")


def backup_location(sequence: str, remaining: float | None) -> Path | None:
    """Resolve the cache key without falling through to an unmounted local directory."""
    configured = os.getenv("PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT")
    if not configured or (remaining is not None and remaining < 15):
        return None
    root = Path(configured)
    if not root.is_absolute() or root == Path("/"):
        log.warning("Ignoring invalid Hybrid backup mount")
        return None
    try:
        subprocess.run(["mountpoint", "-q", "--", str(root)], check=True, timeout=1)
    except (OSError, subprocess.SubprocessError):
        log.info("Hybrid backup mount is unavailable")
        return None
    release = search_release() or ""
    key = sha256(f"{TRROSETTA_MODEL_SHA256}\n{release}\n{sequence}".encode()).hexdigest()
    return root / f"{key}.zip"


def download_backup(
    remote: Path, destination: Path, limit: int, *, context: ExecutionContext | None = None
) -> None:
    """Read at most one byte beyond the limit to detect an oversized object."""
    deadline = _transfer_deadline(context, _READ_SECONDS)
    with destination.open("wb") as stream:
        subprocess.run(
            ["head", "-c", str(limit + 1), "--", str(remote)],
            stdout=stream,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=_time_left(deadline, _READ_SECONDS),
        )
    if destination.stat().st_size > limit:
        raise ValueError("Hybrid backup exceeds its size limit")


def publish_backup_file(
    remote: Path, local: Path, *, context: ExecutionContext | None = None
) -> bool:
    """Publish a complete file and verify its readback before acknowledging it."""
    deadline = _transfer_deadline(context, _PUBLISH_SECONDS)
    temporary = remote.with_name(f".{remote.stem}-{uuid4().hex}.tmp")
    started_upload = False
    renamed = False
    phase = "prepare"
    try:
        with local.open("rb") as stream:
            payload = stream.read(_MAX_BUNDLE_BYTES + 1)
        if len(payload) > _MAX_BUNDLE_BYTES:
            raise ValueError("Hybrid backup exceeds its size limit")
        phase = "upload"
        timeout = _time_left(deadline, 12.0)
        started_upload = True
        subprocess.run(
            ["cp", "--", str(local), str(temporary)],
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=timeout,
        )
        phase = "rename"
        subprocess.run(
            ["mv", "-T", "--", str(temporary), str(remote)],
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=_time_left(deadline, 5.0),
        )
        renamed = True
        phase = "readback"
        readback = subprocess.run(
            ["head", "-c", str(len(payload) + 1), "--", str(remote)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=_time_left(deadline, _READ_SECONDS),
        ).stdout
        if sha256(readback).digest() != sha256(payload).digest():
            raise ValueError("Hybrid backup readback differs")
        return True
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        log.warning("Hybrid backup %s failed: %s", phase, type(error).__name__)
        return False
    finally:
        if started_upload and not renamed:
            try:
                subprocess.run(
                    ["unlink", "--", str(temporary)],
                    timeout=1,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                log.info("Hybrid backup mount could not clean temporary upload")


def restore_backup(
    remote: Path,
    work: Path,
    index: Path,
    sequence: str,
    context: ExecutionContext,
) -> bool:
    """Download bounded bytes and rebuild the local index after scientific verification."""
    bundle = work / "restore.zip"
    restored = False
    try:
        download_backup(remote, bundle, _MAX_BUNDLE_BYTES, context=context)
        context.checkpoint()
        with ZipFile(bundle) as archive:
            names = archive.namelist()
            if len(names) != len(_LIMITS) or set(names) != _LIMITS.keys():
                raise ValueError("Unexpected Hybrid backup members")
            for name, limit in _LIMITS.items():
                if archive.getinfo(name).file_size > limit:
                    raise ValueError("Oversized Hybrid backup member")
                (work / name).write_bytes(archive.read(name))
        search = json.loads((work / "search.json").read_bytes())
        if not isinstance(search, dict):
            raise TypeError("Invalid Hybrid backup search provenance")
        if not search_receipt_current(search):
            raise ValueError("Hybrid backup database release differs")
        alignment = work / "alignment.a3m"
        rows, _, _ = load_alignment(alignment)
        if rows[0] != sequence or len(rows) < 2:
            raise ValueError("Hybrid backup alignment differs from the query")
        register_pair_geometry(
            sequence,
            work / "distributions.npz",
            work / "prediction.json",
            index,
            writable=True,
            alignment=alignment,
            alignment_search=search,
        )
        restored = True
        return True
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        BadZipFile,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        log.info("Hybrid backup unavailable for restore: %s", type(error).__name__)
        return False
    finally:
        bundle.unlink(missing_ok=True)
        if not restored:
            for member in _LIMITS:
                (work / member).unlink(missing_ok=True)


def write_backup(
    remote: Path,
    work: Path,
    alignment: Path,
    packet: Path,
    receipt: Path,
    search: dict,
    context: ExecutionContext,
) -> bool:
    """Publish a single archive using a temporary remote name and an atomic rename."""
    bundle = work / "backup.zip"
    try:
        with ZipFile(bundle, "w") as archive:
            archive.write(alignment, "alignment.a3m")
            archive.write(packet, "distributions.npz")
            archive.write(receipt, "prediction.json")
            archive.writestr("search.json", json.dumps(search))
        bundle.chmod(0o600)
        return publish_backup_file(remote, bundle, context=context)
    except OSError as error:
        log.warning("Could not build Hybrid backup: %s", type(error).__name__)
        return False
    finally:
        bundle.unlink(missing_ok=True)


def backup_generated_entry(
    sequence: str, alignment: Path, cache: Path, search: dict, context: ExecutionContext
) -> str | None:
    """Retry writeback from a valid warm entry after an intermittent outage."""
    if not search_receipt_current(search):
        return None
    remote = backup_location(sequence, context.remaining_seconds())
    if remote is None:
        defer_backup(cache, sequence)
        return None
    try:
        # Both layouts are produced by the worker: inference and restored portable bundles.
        if not alignment.resolve().is_relative_to(cache.resolve()):
            raise ValueError("Hybrid backup source is outside the query cache")
        if alignment.name == "query.a3m":
            prediction = alignment.parent / "prediction"
        else:
            prediction = alignment.parent
        marker = prediction / "backup-destination"
        if marker.is_file() and marker.read_text() == str(remote):
            (cache / BACKUP_PENDING).unlink(missing_ok=True)
            return "published"
        with TemporaryDirectory(dir=cache, prefix="backup-") as scratch:
            if write_backup(
                remote,
                Path(scratch),
                alignment,
                prediction / "distributions.npz",
                prediction / "prediction.json",
                search,
                context,
            ):
                marker.write_text(str(remote))
                (cache / BACKUP_PENDING).unlink(missing_ok=True)
                return "published"
    except (OSError, ValueError) as error:
        log.warning("Hybrid backup could not publish local entry: %s", type(error).__name__)
    defer_backup(cache, sequence)
    return "unavailable"
