"""Resolve or prepare distribution-only guidance within a solver's wall budget."""

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from time import monotonic

from proteinlab.engine.casp.alignment_cache import MAX_ALIGNMENT_BYTES, retained_alignment
from proteinlab.engine.casp.alignment_search import (
    retrieve_alignment,
    search_alignment,
    search_receipt_current,
    search_release,
    wait_for_preparation,
)
from proteinlab.engine.casp.generated_cache import generated_cache_entry
from proteinlab.engine.casp.guidance_backup import (
    BACKUP_PENDING,
    backup_generated_entry,
    backup_location,
    defer_backup,
    download_backup,
    publish_backup_file,
    restore_backup,
)
from proteinlab.engine.casp.pair_geometry_cache import (
    geometry_index,
    guided_inputs,
    register_pair_geometry,
)
from proteinlab.engine.casp.pair_inference import load_alignment
from proteinlab.engine.contracts import ExecutionContext, normalize_sequence
from proteinlab.engine.scientific_storage import SCIENTIFIC_MOUNT, require_scientific_storage

log = logging.getLogger(__name__)
MODEL_ROOT = SCIENTIFIC_MOUNT / ".local/casp-models/trrosetta-v1"


def prepare_guidance(
    sequence: str, context: ExecutionContext, *, use_fragment_fusion: bool = False
):
    guide, status, inputs = guided_inputs(
        sequence, context, use_fragment_fusion=use_fragment_fusion
    )
    if use_fragment_fusion or status["status"] != "unavailable":
        return guide, status, inputs

    def unavailable(reason: str, *, state: str = "unavailable"):
        return None, {"status": state, "reason": reason, "cache_reason": status["reason"]}, {}

    model = Path(os.environ.get("PROTEINLAB_CASP_TRROSETTA_MODEL", str(MODEL_ROOT / "savedmodel")))
    if not model.is_dir():
        return unavailable(f"{status['reason']}. Local trRosetta is unconfigured")
    limit = context.remaining_seconds()
    if limit is not None and limit < 12:
        return unavailable("Insufficient wall budget to prepare learned guidance", state="skipped")
    alignment, intake = retained_alignment(sequence, context)
    if alignment is None:
        return unavailable(f"No eligible exact-sequence alignment ({intake['status']})")

    index = geometry_index()
    default_packages = MODEL_ROOT / "packages"
    packages_value = os.environ.get("PROTEINLAB_CASP_TRROSETTA_PACKAGES")
    packages = (
        Path(packages_value)
        if packages_value
        else (default_packages if default_packages.is_dir() else None)
    )
    scratch = None
    published = False
    try:
        resources = (model, index) if packages is None else (model, index, packages)
        if any(not path.is_absolute() for path in resources):
            raise ValueError("Local trRosetta resources require absolute paths")
        require_scientific_storage(*resources)
        cache = index.parent / "inferred"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        scratch = Path(mkdtemp(dir=cache, prefix=sha256(sequence.encode()).hexdigest()[:12] + "-"))
        msa = scratch / "retained.a3m"
        msa.write_bytes(alignment)
        output = scratch / "prediction"
        env = os.environ.copy()
        # A source checkout or installed application can both resolve this module in the child.
        python_paths = [str(Path(__file__).resolve().parents[3])]
        if packages is not None:
            python_paths.insert(0, str(packages))
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        limit = context.remaining_seconds()
        deadline = monotonic() + (30 if limit is None else min(30, limit / 3))
        with (
            (scratch / "inference.log").open("wb") as stream,
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "proteinlab.engine.casp.pair_inference",
                    "--msa",
                    str(msa),
                    "--model",
                    str(model),
                    "--output",
                    str(output),
                ],
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                while process.poll() is None:
                    context.checkpoint()
                    left = deadline - monotonic()
                    if left <= 0:
                        return unavailable("Local trRosetta inference timed out", state="failed")
                    try:
                        process.wait(timeout=min(0.25, left))
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                log.warning("Local trRosetta exited with status %d", process.returncode)
                return unavailable("Local trRosetta inference failed", state="failed")
        context.checkpoint()
        register_pair_geometry(
            sequence,
            output / "distributions.npz",
            output / "prediction.json",
            index,
            alignment=msa,
        )
        published = True
    except (OSError, ValueError, KeyError, TypeError):
        log.exception("Could not prepare local trRosetta distributions")
        return unavailable(
            "Local trRosetta resources or output failed verification", state="failed"
        )
    finally:
        if scratch is not None and not published:
            rmtree(scratch)

    guide, learned, inputs = guided_inputs(sequence, context)
    return guide, {**learned, "inference": "local-trrosetta"}, inputs


def guidance_resources_revision() -> str | None:
    """Identify configured input releases independently of the numerical solver version."""
    identity = (
        os.getenv("PROTEINLAB_CASP_DRIVE_INDEX_SHA256"),
        search_release(),
    )
    if not any(identity):
        return None
    return sha256(json.dumps(identity).encode()).hexdigest()


def saved_guidance_resources_current(guidance: dict) -> bool:
    expected = guidance_resources_revision()
    if expected is not None and guidance.get("resource_revision") != expected:
        return False
    # Older results could mark an index outage as a reusable no-homolog fallback.
    geometry = guidance.get("geometry") or {}
    indexed = geometry.get("indexed") or {}
    return not (
        os.getenv("PROTEINLAB_CASP_DRIVE_INDEX_SHA256")
        and geometry.get("reason") == "No eligible sequence alignment"
        and (
            indexed.get("status") == "rejected"
            or indexed.get("reason") == "Pair geometry index absent"
        )
    )


def automatic_cache_root() -> Path:
    return SCIENTIFIC_MOUNT / ".local/casp-automatic-v1"


def prepare_automatic_guidance(
    sequence: str, context: ExecutionContext, publish: Callable[[str], None]
):
    """Reuse trusted inputs, then prepare new guidance in the writable scientific cache."""
    guide, indexed, inputs = guided_inputs(sequence, context)
    pinned_index = bool(os.getenv("PROTEINLAB_CASP_DRIVE_INDEX_SHA256"))
    if pinned_index and indexed.get("search_input_failure"):
        indexed["retryable"] = True
    if guide is not None:
        return guide, indexed, inputs
    index_needs_retry = pinned_index and indexed.get("index_status") != "no-match"
    key = sha256(sequence.encode()).hexdigest()
    cache = automatic_cache_root() / key
    index = cache / "geometry.json"
    local, local_status, local_inputs = guided_inputs(sequence, context, local_index=index)
    if (
        local is not None
        and not local_status.get("search_input_failure")
        and search_receipt_current(local_status.get("alignment_search", {}))
    ):
        if (alignment := local_inputs.get("alignment_path")) and (
            backed_up := backup_generated_entry(
                sequence, alignment, cache, local_status.get("alignment_search", {}), context
            )
        ):
            local_status["backup"] = backed_up
        if index_needs_retry:
            local_status.update(retryable=True, indexed=indexed)
        return local, {**local_status, "inference": "cached-local-trrosetta"}, local_inputs

    def unavailable(reason: str, *, retryable: bool = True, **details):
        status = {
            "status": "unavailable",
            "reason": reason,
            "retryable": retryable,
            "indexed": indexed,
            **details,
        }
        log.info("Automatic Hybrid guidance unavailable: %s (%s)", reason, details)
        return None, status, {}

    # The existing guide needs four supported pairs at separation six or more.
    # A shorter chain with fewer possible pairs cannot pass regardless of model output.
    possible = max(0, len(sequence) - 6)
    if possible * (possible + 1) // 2 < 4:
        return unavailable("Too few nonlocal residue pairs for learned guidance", retryable=False)
    if (remaining := context.remaining_seconds()) is not None and remaining < 12:
        return unavailable("Insufficient wall budget to prepare learned guidance")

    work = None
    keep = False
    try:
        require_scientific_storage(cache)
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        work = Path(mkdtemp(dir=cache, prefix="prepare-"))
        remote = backup_location(sequence, context.remaining_seconds())
        if remote is not None and restore_backup(remote, work, index, sequence, context):
            keep = True
            guide, status, inputs = guided_inputs(sequence, context, local_index=index)
            try:
                (work / "backup-destination").write_text(str(remote))
            except OSError:
                log.info("Could not record the restored guidance backup location")
            if index_needs_retry:
                status.update(retryable=True, indexed=indexed)
            return guide, {**status, "inference": "restored-generated-guidance"}, inputs
        alignment, search = retained_alignment(sequence, context)
        if alignment is None:
            alignment, search = _automatic_alignment(
                sequence, work, cache, context, publish, remote
            )
        if alignment is None:
            return unavailable(
                "No eligible sequence alignment",
                retryable=index_needs_retry or search.get("status") != "no-eligible-homologs",
                alignment_search=search,
            )

        msa = work / "query.a3m"
        msa.write_bytes(alignment)
        rows, _, _ = load_alignment(msa)
        if rows[0] != sequence or len(rows) < 2:
            return unavailable(
                "Alignment did not supply eligible homologs", alignment_search=search
            )

        model = Path(os.getenv("PROTEINLAB_CASP_TRROSETTA_MODEL", str(MODEL_ROOT / "savedmodel")))
        packages = Path(
            os.getenv("PROTEINLAB_CASP_TRROSETTA_PACKAGES", str(MODEL_ROOT / "packages"))
        )
        if not (model / "saved_model.pb").is_file():
            return unavailable("Local trRosetta model is unavailable", alignment_search=search)
        output = work / "prediction"
        env = os.environ.copy()
        source = Path(__file__).resolve().parents[3]
        env["PYTHONPATH"] = os.pathsep.join((str(packages), str(source)))
        limit = context.remaining_seconds()
        allowance = 30.0 if limit is None else min(30.0, limit / 3)
        publish("casp_generate_guidance")
        with (
            (work / "inference.log").open("wb") as stream,
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "proteinlab.engine.casp.pair_inference",
                    "--msa",
                    str(msa),
                    "--model",
                    str(model),
                    "--output",
                    str(output),
                ],
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                if not wait_for_preparation(process, context, allowance):
                    return unavailable("Local trRosetta timed out", alignment_search=search)
                if process.returncode:
                    lines = (work / "inference.log").read_text(errors="replace").splitlines()
                    log.warning(
                        "trRosetta exited with status %d: %s", process.returncode, lines[-4:]
                    )
                    return unavailable("Local trRosetta inference failed", alignment_search=search)
            finally:
                if process.poll() is None:
                    process.kill()

        register_pair_geometry(
            sequence,
            output / "distributions.npz",
            output / "prediction.json",
            index,
            writable=True,
            alignment=msa,
            alignment_search=search,
        )
        keep = True
        guide, status, inputs = guided_inputs(sequence, context, local_index=index)
        if guide is not None and (
            backed_up := backup_generated_entry(sequence, msa, cache, search, context)
        ):
            status["backup"] = backed_up
        if search.get("search_incomplete"):
            status["retryable"] = True
        if index_needs_retry:
            status.update(retryable=True, indexed=indexed)
        return guide, {**status, "inference": "local-trrosetta"}, inputs
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        log.warning("Automatic Hybrid preparation rejected: %s", error)
        return unavailable(str(error))
    finally:
        if work is not None and not keep:
            rmtree(work)


def _read_automatic_alignment(
    cached: Path,
    sequence: str,
    work: Path,
) -> tuple[bytes, dict]:
    require_scientific_storage(cached)
    with cached.open("rb") as stream:
        record = json.loads(stream.read(MAX_ALIGNMENT_BYTES + 65536))
    payload = record["a3m"].encode("ascii")
    if (
        not search_receipt_current(record["search"])
        or record["sequence_sha256"] != sha256(sequence.encode()).hexdigest()
        or record["alignment_sha256"] != sha256(payload).hexdigest()
    ):
        raise ValueError("Alignment cache receipt differs")
    check = work / "check.a3m"
    check.write_bytes(payload)
    try:
        rows, _, _ = load_alignment(check)
    finally:
        check.unlink()
    if rows[0] != sequence or len(rows) < 2:
        raise ValueError("Cached alignment does not supply eligible homologs")
    return payload, record["search"]


def _backup_cached_alignment(remote: Path | None, cached: Path, context: ExecutionContext) -> bool:
    if remote is None:
        return False
    marker = cached.parent / "alignment-backup-destination"
    try:
        if marker.is_file() and marker.read_text() == str(remote):
            return True
        if publish_backup_file(remote, cached, context=context):
            marker.write_text(str(remote))
            return True
    except OSError:
        log.info("Could not record the saved alignment backup location")
    return False


def _automatic_alignment(
    sequence: str,
    work: Path,
    cache: Path,
    context: ExecutionContext,
    publish: Callable[[str], None],
    remote: Path | None,
) -> tuple[bytes | None, dict]:
    cached = cache / "alignment.json"
    release = search_release()
    remote_alignment = remote.with_suffix(".alignment.json") if remote is not None else None
    marker = cache / "alignment-backup-destination"
    if release and cached.is_file():
        try:
            payload, search = _read_automatic_alignment(cached, sequence, work)
            remaining = context.remaining_seconds()
            if not (
                (remaining is None or remaining >= 30)
                and _backup_cached_alignment(remote_alignment, cached, context)
            ):
                defer_backup(cache, sequence)
            return payload, {**search, "status": "cached-search-alignment"}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            log.info("Ignoring rejected automatic alignment cache: %s", error)
    remaining = context.remaining_seconds()
    if release and remote_alignment is not None and (remaining is None or remaining >= 30):
        candidate = work / "restored-alignment.json"
        try:
            download_backup(remote_alignment, candidate, MAX_ALIGNMENT_BYTES + 65536, context=context)
            payload, search = _read_automatic_alignment(candidate, sequence, work)
            candidate.chmod(0o600)
            candidate.replace(cached)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            log.info("No verified alignment backup for the current query and database release")
        else:
            try:
                marker.write_text(str(remote_alignment))
            except OSError:
                log.info("Could not record the restored alignment backup location")
            return payload, {**search, "status": "restored-search-alignment"}
        finally:
            candidate.unlink(missing_ok=True)
    payload, metadata = retrieve_alignment(sequence, work, context, publish, search_alignment)
    if payload is None or metadata.get("search_incomplete"):
        return payload, metadata
    with NamedTemporaryFile(dir=work, mode="w", encoding="ascii", delete=False) as stream:
        json.dump(
            {
                "sequence_sha256": sha256(sequence.encode()).hexdigest(),
                "alignment_sha256": sha256(payload).hexdigest(),
                "a3m": payload.decode("ascii"),
                "search": metadata,
            },
            stream,
        )
    Path(stream.name).replace(cached)
    remaining = context.remaining_seconds()
    if not (
        (remaining is None or remaining >= 30)
        and _backup_cached_alignment(remote_alignment, cached, context)
    ):
        defer_backup(cache, sequence)
    return payload, metadata


def retry_pending_backup() -> None:
    """Reverify and publish one retained entry without running a fold or search."""
    root = automatic_cache_root()
    pending = min(
        root.glob(f"*/{BACKUP_PENDING}"), key=lambda path: path.stat().st_mtime_ns, default=None
    )
    if pending is None:
        return
    cache = pending.parent
    require_scientific_storage(cache, pending)
    try:
        with pending.open("rb") as stream:
            sequence = stream.read(129).decode("ascii")
        if (
            not 4 <= len(sequence) <= 128
            or normalize_sequence(sequence) != sequence
            or cache.name != sha256(sequence.encode()).hexdigest()
        ):
            raise ValueError("Invalid Hybrid backup retry receipt")
    except ValueError:
        pending.unlink(missing_ok=True)
        return
    context = ExecutionContext()
    with generated_cache_entry(root, sequence, context, update_recency=False):
        if not pending.is_file():
            return
        pending.touch()
        remote = backup_location(sequence, None)
        if remote is None:
            return
        guide, state, inputs = guided_inputs(sequence, context, local_index=cache / "geometry.json")
        alignment = inputs.get("alignment_path")
        search = state.get("alignment_search", {})
        if guide is not None and alignment is not None and search_receipt_current(search):
            backup_generated_entry(sequence, alignment, cache, search, context)
            return
        cached = cache / "alignment.json"
        if not cached.is_file():
            pending.unlink(missing_ok=True)
            return
        with TemporaryDirectory(dir=cache, prefix="retry-alignment-") as work:
            try:
                _read_automatic_alignment(cached, sequence, Path(work))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pending.unlink(missing_ok=True)
                return
        if _backup_cached_alignment(remote.with_suffix(".alignment.json"), cached, context):
            pending.unlink(missing_ok=True)
