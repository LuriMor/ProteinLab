"""Validated E-only intake of retained sequence-search alignment packets.

The index is provisioned separately from folding. No arbitrary filesystem scan,
sequence upload, database search or target-coordinate access occurs here.
"""

import json
from hashlib import sha256
from os import environ
from pathlib import Path

from proteinlab.engine.casp.blast_alignment import project_blast_text
from proteinlab.engine.contracts import ExecutionContext, normalize_sequence
from proteinlab.engine.scientific_storage import (
    SCIENTIFIC_MOUNT,
    SCIENTIFIC_READ_ROOT,
    require_scientific_assets,
)

INDEX_SCHEMA = "proteinlab-casp-alignment-index-v1"
DEFAULT_INDEX = (
    SCIENTIFIC_READ_ROOT or SCIENTIFIC_MOUNT
) / ".local/casp-input-cache/alignment-index.json"
MAX_ALIGNMENT_BYTES = 16 * 1024 * 1024


def _payload(path: Path, limit: int) -> bytes:
    require_scientific_assets(path)
    if not path.is_absolute() or path.stat().st_size > limit:
        raise ValueError("Retained alignment requires a bounded absolute E: path")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Retained alignment resource exceeds its size bound")
    return data


def _digest(value: object) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("Retained alignment requires explicit SHA-256 provenance")
    return value


def retained_alignment(
    sequence: str,
    context: ExecutionContext,
) -> tuple[bytes | None, dict]:
    """Return an immutable exact-query, source-verified A3M byte snapshot.

    Invalid or missing optional cache entries return explicit missingness so
    preparation can use its ordinary local fallback. Explicit user A3M inputs
    are handled separately and keep their fail-on-invalid behavior.
    """
    sequence = normalize_sequence(sequence)
    key = sha256(sequence.encode()).hexdigest()
    index = Path(environ.get("PROTEINLAB_CASP_ALIGNMENT_INDEX", str(DEFAULT_INDEX)))
    context.checkpoint()
    if not index.is_file():
        return None, {"status": "unavailable", "reason": "retained alignment index absent"}
    try:
        raw_index = _payload(index, 1024 * 1024)
        manifest = json.loads(raw_index)
        if manifest["schema"] != INDEX_SCHEMA or not isinstance(manifest["records"], dict):
            raise ValueError("Unsupported retained alignment index schema")
        row = manifest["records"].get(key)
        if row is None:
            return None, {"status": "no-exact-query", "indexed_queries": len(manifest["records"])}
        remaining = context.remaining_seconds()
        if remaining is not None and remaining < 0.5:
            return None, {
                "status": "skipped",
                "reason": "less than 0.5 seconds for source validation",
            }
        if row["kind"] != "retained-blastp2.2.26" or row["query_sha256"] != key:
            raise ValueError("Retained alignment kind/query identity mismatch")
        query = _payload(Path(row["query_fasta_path"]), 65536)
        if sha256(query).hexdigest() != _digest(row["query_fasta_sha256"]):
            raise ValueError("Retained query FASTA checksum mismatch")
        query_lines = query.decode("ascii").splitlines()
        if (
            not query_lines
            or not query_lines[0].startswith(">")
            or any(line.startswith(">") for line in query_lines[1:])
            or normalize_sequence("".join(query_lines[1:])) != sequence
        ):
            raise ValueError("Retained source query FASTA differs from submitted sequence")
        database, tool = row["database"], row["tool"]
        for field in ("name", "snapshot", "source_url", "snapshot_date", "eligibility"):
            if not isinstance(database[field], str) or not database[field].strip():
                raise ValueError("Retained alignment database provenance is incomplete")
        _digest(database["archive_sha256"])
        if tool["name"] != "BLASTP" or tool["version"] != "2.2.26":
            raise ValueError("Unsupported retained alignment search tool")
        _digest(tool["binary_sha256"])
        gates = row["projection"]
        if (
            type(gates["iteration"]) is not int
            or not 1 <= gates["iteration"] <= 3
            or isinstance(gates["max_e_value"], bool)
            or not 0 <= gates["max_e_value"] <= 0.001
            or isinstance(gates["min_query_coverage"], bool)
            or not 0.65 <= gates["min_query_coverage"] <= 1
            or type(gates["max_rows"]) is not int
            or not 2 <= gates["max_rows"] <= 256
        ):
            raise ValueError("Retained alignment projection gates are unsupported")
        path = Path(row["alignment_path"])
        alignment = _payload(path, MAX_ALIGNMENT_BYTES)
        if sha256(alignment).hexdigest() != _digest(row["alignment_sha256"]):
            raise ValueError("Retained A3M checksum mismatch")
        raw_report = _payload(Path(row["report_path"]), 8 * 1024 * 1024)
        if sha256(raw_report).hexdigest() != _digest(row["report_sha256"]):
            raise ValueError("Retained BLAST source checksum mismatch")
        context.checkpoint()
        projection = project_blast_text(raw_report.decode("ascii"), sequence, **gates)
        if projection.a3m().encode("ascii") != alignment:
            raise ValueError("Retained A3M does not reproduce its exact source/gates")
        context.checkpoint()
        receipt = {
            **projection.provenance,
            "kind": row["kind"],
            "index_sha256": sha256(raw_index).hexdigest(),
            "alignment_sha256": row["alignment_sha256"],
            "source_query_sha256": row["query_fasta_sha256"],
            "database": database,
            "tool": tool,
            "resource_scope": "exact indexed queries only; not general sequence-search coverage",
            "quality_limit": "sequence significance/depth are not calibrated contact accuracy",
            "source_validation": "report checksum, exact-query anchors and full A3M regeneration",
            "network_requests": 0,
        }
        if len(projection.rows) < 2:
            return None, {**receipt, "status": "no-usable-homologs"}
        return alignment, {**receipt, "status": "cached-retained-profile"}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, {"status": "rejected", "reason": str(error)}
