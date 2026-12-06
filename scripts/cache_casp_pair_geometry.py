#!/usr/bin/env python3
"""Index one externally inferred trRosetta geometry packet on scientific storage."""

import argparse
import fcntl
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from proteinlab.engine.casp.pair_geometry import (
    MAX_PACKET_BYTES,
    TRROSETTA_MODEL_SHA256,
    read_pair_geometry,
)
from proteinlab.engine.casp.pair_geometry_cache import DEFAULT_INDEX, INDEX_SCHEMA
from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.scientific_storage import require_scientific_storage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    packet, receipt, index = (path.resolve() for path in (args.packet, args.receipt, args.index))
    require_scientific_storage(packet, receipt, index)
    lines = args.fasta.read_text().splitlines()
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        raise ValueError("Expected one query in the FASTA file")
    sequence = normalize_sequence("".join(lines[1:]))
    if not 4 <= len(sequence) <= 128:
        raise ValueError("Expected a ProteinLab-CASP sequence from 4 to 128 residues")
    query = sha256(sequence.encode()).hexdigest()
    with packet.open("rb") as stream:
        payload = stream.read(MAX_PACKET_BYTES + 1)
    guide = read_pair_geometry(sequence, payload)
    digest = sha256(payload).hexdigest()
    record = json.loads(receipt.read_bytes())
    if (
        record["sequence_sha256"] != query
        or record["distributions_sha256"] != digest
        or record["model_sha256"] != TRROSETTA_MODEL_SHA256
        or record.get("coordinate_outputs") != 0
    ):
        raise ValueError("The receipt does not verify this geometry-only packet")
    msa_sha = record["source_msa_sha256"]
    if not isinstance(msa_sha, str) or len(msa_sha) != 64 or set(msa_sha) - set("0123456789abcdef"):
        raise ValueError("The receipt must identify its alignment by SHA-256")
    index.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with index.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = (
            json.loads(index.read_bytes())
            if index.exists()
            else {"schema": INDEX_SCHEMA, "records": {}}
        )
        if manifest["schema"] != INDEX_SCHEMA:
            raise ValueError("Unexpected learned pair geometry index schema")
        manifest["records"][query] = {
            "sequence_sha256": query,
            "model_sha256": TRROSETTA_MODEL_SHA256,
            "source_msa_sha256": msa_sha,
            "distributions_sha256": digest,
            "path": str(packet),
        }
        with NamedTemporaryFile(dir=index.parent, mode="w", delete=False) as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        Path(stream.name).replace(index)
    print(f"Indexed {len(guide.pairs)} learned geometry pairs for {query}")


if __name__ == "__main__":
    main()
