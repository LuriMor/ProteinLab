"""Resolve precomputed distribution-only guidance from an exact sequence receipt on E:."""

import fcntl
import json
from hashlib import sha256
from os import environ
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from proteinlab.engine.casp.pair_geometry import (
    MAX_PACKET_BYTES,
    PAIR_GEOMETRY_POLICY,
    TRROSETTA_MODEL,
    TRROSETTA_MODEL_SHA256,
    PairGeometryGuide,
    read_pair_geometry,
)
from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.scientific_storage import (
    SCIENTIFIC_MOUNT,
    SCIENTIFIC_READ_ROOT,
    require_readonly_assets,
    require_scientific_assets,
    require_scientific_storage,
)

INDEX_SCHEMA = "proteinlab-casp-pair-geometry-index-v1"
DEFAULT_INDEX = (
    SCIENTIFIC_READ_ROOT or SCIENTIFIC_MOUNT
) / ".local/casp-input-cache/pair-geometry-index.json"


def _read(path: Path, limit: int, *, writable: bool = False) -> bytes:
    read_root = environ.get("PROTEINLAB_CASP_PAIR_GEOMETRY_ROOT")
    if writable:
        require_scientific_storage(path)
    elif read_root:
        require_readonly_assets(Path(read_root), path)
    else:
        require_scientific_assets(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Pair geometry requires an absolute file on the scientific volume")
    with path.open("rb") as file:
        result = file.read(limit + 1)
    if len(result) > limit:
        raise ValueError("Pair geometry input exceeds its size limit")
    return result


def geometry_index() -> Path:
    return Path(environ.get("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(DEFAULT_INDEX)))


def _sha256(value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("Pair geometry requires explicit SHA-256 provenance")
    return value


_PREPARATION_LIMITS = {
    "alignment": 16 << 20,
    "secondary": 65536,
    "fragment": 64 << 20,
    "fragment_metric": 164000,
}


def _read_fragment_metric(sequence: str, payload: bytes):
    from proteinlab.research.fragment_metric_packet import read_fragment_metric

    return read_fragment_metric(sequence, payload)


def guided_inputs(
    sequence: str,
    context: ExecutionContext,
    *,
    use_preparation: bool = True,
    use_fragment_fusion: bool = False,
    local_index: Path | None = None,
) -> tuple[PairGeometryGuide | None, dict, dict]:
    """Read an exact-query distribution packet and its optional search input receipts."""
    key = sha256(sequence.encode()).hexdigest()
    index = local_index if local_index is not None else geometry_index()
    writable = local_index is not None
    context.checkpoint()
    try:
        if not index.is_file():
            return None, {"status": "unavailable", "reason": "Pair geometry index absent"}, {}
        manifest = json.loads(_read(index, 1024 * 1024, writable=writable))
        if manifest["schema"] != INDEX_SCHEMA:
            raise ValueError("Unexpected learned pair geometry index schema")
        records = manifest["records"]
        if not isinstance(records, dict):
            raise TypeError("Pair geometry index records must be an object")
        if key not in records:
            return None, {
                "status": "unavailable",
                "reason": "No exact sequence geometry receipt",
                "index_status": "no-match",
            }, {}
        row = records[key]
    except (KeyError, OSError, TypeError, ValueError) as error:
        return None, {"status": "rejected", "reason": str(error)}, {}
    try:
        if row["sequence_sha256"] != key or row["model_sha256"] != TRROSETTA_MODEL_SHA256:
            raise ValueError("Pair geometry receipt query or model digest differs")
        msa_sha = _sha256(row["source_msa_sha256"])
        raw = _read(Path(row["path"]), MAX_PACKET_BYTES, writable=writable)
        digest = sha256(raw).hexdigest()
        if digest != row["distributions_sha256"]:
            raise ValueError("Pair geometry packet checksum differs")
        guide = read_pair_geometry(sequence, raw)
    except (BadZipFile, OSError, KeyError, TypeError, ValueError) as error:
        return None, {"status": "rejected", "reason": str(error)}, {}
    context.checkpoint()
    status = {
        "status": "ready",
        "mode": "ai_pair_geometry",
        "model": TRROSETTA_MODEL,
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "source_msa_sha256": msa_sha,
        "geometry_sha256": digest,
        "policy": PAIR_GEOMETRY_POLICY,
        "pairs": len(guide.pairs),
    }
    if isinstance(search := row.get("alignment_search"), dict):
        status["alignment_search"] = search
    preparation = {}
    if use_preparation and row.get("preparation"):
        try:
            receipts = row["preparation"]
            for name, receipt in receipts.items():
                path = Path(receipt["path"])
                expected = _sha256(receipt["sha256"])
                if name == "fragment_metric" and not use_fragment_fusion:
                    continue
                payload = _read(path, _PREPARATION_LIMITS[name], writable=writable)
                if sha256(payload).hexdigest() != expected:
                    raise ValueError(f"Search {name} checksum differs")
                if name == "fragment_metric":
                    preparation[name] = _read_fragment_metric(sequence, payload)
                    continue
                preparation[f"{name}_path"] = path
                if name == "fragment":
                    preparation["fragment_sha256"] = expected
            status["search_inputs"] = {
                name: receipt["sha256"]
                for name, receipt in receipts.items()
                if name != "fragment_metric" or use_fragment_fusion
            }
        except (OSError, AttributeError, KeyError, TypeError, ValueError):
            status["search_input_failure"] = "Indexed search inputs failed verification"
            preparation.clear()
    context.checkpoint()
    return guide, status, preparation


def cached_pair_geometry(
    sequence: str, context: ExecutionContext
) -> tuple[PairGeometryGuide | None, dict]:
    guide, status, _ = guided_inputs(sequence, context, use_preparation=False)
    return guide, status


def register_pair_geometry(
    sequence: str,
    packet: Path,
    receipt: Path,
    index: Path,
    *,
    writable: bool = False,
    alignment_search: dict | None = None,
    **preparation: Path,
) -> int:
    """Atomically publish a verified distribution-only packet and optional search inputs."""
    require_scientific_storage(packet, receipt, index)
    if not index.is_absolute():
        raise ValueError("Pair geometry index must be an absolute scientific path")
    query = sha256(sequence.encode()).hexdigest()
    content = _read(packet, MAX_PACKET_BYTES, writable=writable)
    guide = read_pair_geometry(sequence, content)
    digest = sha256(content).hexdigest()
    record = json.loads(_read(receipt, 65536, writable=writable))
    if (
        record["sequence_sha256"] != query
        or record["distributions_sha256"] != digest
        or record["model_sha256"] != TRROSETTA_MODEL_SHA256
        or record.get("coordinate_outputs") != 0
    ):
        raise ValueError("The receipt does not verify this geometry-only packet")
    row = {
        "sequence_sha256": query,
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "source_msa_sha256": _sha256(record["source_msa_sha256"]),
        "distributions_sha256": digest,
        "path": str(packet),
    }
    if alignment_search is not None:
        row["alignment_search"] = alignment_search
    if writable and (alignment := preparation.get("alignment")):
        actual = sha256(
            _read(alignment, _PREPARATION_LIMITS["alignment"], writable=writable)
        ).hexdigest()
        if actual != row["source_msa_sha256"]:
            raise ValueError("Alignment does not match the geometry inference receipt")
    if metric := preparation.get("fragment_metric"):
        _read_fragment_metric(
            sequence, _read(metric, _PREPARATION_LIMITS["fragment_metric"], writable=writable)
        )
    if preparation:
        row["preparation"] = {
            name: {
                "path": str(path),
                "sha256": sha256(
                    _read(path, _PREPARATION_LIMITS[name], writable=writable)
                ).hexdigest(),
            }
            for name, path in preparation.items()
        }
    index.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with index.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = (
            json.loads(_read(index, 1024 * 1024, writable=writable))
            if index.exists() and not writable
            else {"schema": INDEX_SCHEMA, "records": {}}
        )
        if manifest["schema"] != INDEX_SCHEMA:
            raise ValueError("Unexpected learned pair geometry index schema")
        manifest["records"][query] = row
        with NamedTemporaryFile(dir=index.parent, mode="w", delete=False) as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        Path(stream.name).replace(index)
    return len(guide.pairs)
