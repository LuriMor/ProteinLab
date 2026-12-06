"""Resolve precomputed distribution-only guidance from an exact sequence receipt on E:."""

import json
from hashlib import sha256
from os import environ
from pathlib import Path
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
from proteinlab.engine.scientific_storage import SCIENTIFIC_MOUNT, require_scientific_storage

INDEX_SCHEMA = "proteinlab-casp-pair-geometry-index-v1"
DEFAULT_INDEX = SCIENTIFIC_MOUNT / ".local/casp-input-cache/pair-geometry-index.json"


def _read(path: Path, limit: int) -> bytes:
    require_scientific_storage(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Pair geometry requires an absolute file on the scientific volume")
    with path.open("rb") as file:
        result = file.read(limit + 1)
    if len(result) > limit:
        raise ValueError("Pair geometry input exceeds its size limit")
    return result


def cached_pair_geometry(
    sequence: str, context: ExecutionContext
) -> tuple[PairGeometryGuide | None, dict]:
    key = sha256(sequence.encode()).hexdigest()
    index = Path(environ.get("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(DEFAULT_INDEX)))
    context.checkpoint()
    if not index.is_file():
        return None, {"status": "unavailable", "reason": "Pair geometry index absent"}
    try:
        manifest = json.loads(_read(index, 1024 * 1024))
        if manifest["schema"] != INDEX_SCHEMA:
            raise ValueError("Unexpected learned pair geometry index schema")
        row = manifest["records"][key]
    except KeyError:
        return None, {"status": "unavailable", "reason": "No exact sequence geometry receipt"}
    except (OSError, TypeError, ValueError) as error:
        return None, {"status": "rejected", "reason": str(error)}
    try:
        if row["sequence_sha256"] != key or row["model_sha256"] != TRROSETTA_MODEL_SHA256:
            raise ValueError("Pair geometry receipt query or model digest differs")
        msa_sha = row["source_msa_sha256"]
        if (
            not isinstance(msa_sha, str)
            or len(msa_sha) != 64
            or set(msa_sha) - set("0123456789abcdef")
        ):
            raise ValueError("Pair geometry requires an alignment SHA-256 receipt")
        raw = _read(Path(row["path"]), MAX_PACKET_BYTES)
        digest = sha256(raw).hexdigest()
        if digest != row["distributions_sha256"]:
            raise ValueError("Pair geometry packet checksum differs")
        guide = read_pair_geometry(sequence, raw)
    except (BadZipFile, OSError, KeyError, TypeError, ValueError) as error:
        return None, {"status": "rejected", "reason": str(error)}
    context.checkpoint()
    return guide, {
        "status": "ready",
        "mode": "ai_pair_geometry",
        "model": TRROSETTA_MODEL,
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "source_msa_sha256": msa_sha,
        "geometry_sha256": digest,
        "policy": PAIR_GEOMETRY_POLICY,
        "pairs": len(guide.pairs),
    }
