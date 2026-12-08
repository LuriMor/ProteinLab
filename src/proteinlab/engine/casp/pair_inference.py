#!/usr/bin/env python3
"""Produce a geometry-only packet using a locally installed trRosetta v1 SavedModel."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from proteinlab.engine.casp.pair_geometry import OUTPUT_BINS, TRROSETTA_MODEL_SHA256
from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.scientific_storage import require_scientific_storage

ALPHABET = "ARNDCQEGHILKMFPSTWYV-"
MAX_ROWS = 3072


def load_alignment(path: Path) -> tuple[list[str], str, int]:
    limit = 16 * 1024 * 1024
    with path.open("rb") as stream:
        source = stream.read(limit + 1)
    return condition_alignment(source)


def condition_alignment(source: bytes) -> tuple[list[str], str, int]:
    if len(source) > 16 * 1024 * 1024:
        raise ValueError("Expected an A3M of at most 16 MiB")
    rows: list[list[str]] = []
    for line in source.rstrip(b"\0\n").decode("ascii").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith(">"):
            rows.append([])
        elif rows:
            rows[-1].append("".join(c for c in line.strip() if not c.islower() and c != "."))
        else:
            raise ValueError("Expected FASTA headers in the A3M")
    projected = ["".join(row) for row in rows]
    if not projected:
        raise ValueError("Empty A3M")
    sequence = projected[0]
    if not 4 <= len(sequence) <= 128 or normalize_sequence(sequence) != sequence:
        raise ValueError("Expected a canonical ungapped query from 4 to 128 residues")
    if any(len(row) != len(sequence) or set(row) - set(ALPHABET + "X") for row in projected):
        raise ValueError("Invalid A3M projection")
    rows_with_gaps = (row.replace("X", "-") for row in projected)
    eligible = list(
        dict.fromkeys(row for row in rows_with_gaps if row.count("-") <= 0.3 * len(sequence))
    )
    if len(eligible) > MAX_ROWS:
        chosen = sorted(eligible[1:], key=lambda row: sha256(row.encode()).digest())[: MAX_ROWS - 1]
    else:
        chosen = eligible[1:]
    return [sequence, *chosen], sha256(source).hexdigest(), len(eligible)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msa", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="SavedModel directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    require_scientific_storage(args.msa, args.output)
    if not args.model.is_absolute():
        raise ValueError("The pinned model path must be absolute")
    model_file = args.model / "saved_model.pb"
    model_hash = sha256()
    with model_file.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            model_hash.update(chunk)
    if model_hash.hexdigest() != TRROSETTA_MODEL_SHA256:
        raise ValueError("The supplied model differs from the pinned trRosetta v1 source")
    rows, msa_sha, eligible_rows = load_alignment(args.msa)
    if len(rows) < 2:
        raise ValueError("Learned guidance requires a query and at least one eligible homolog")
    sequence = rows[0]
    alphabet = {letter: i for i, letter in enumerate(ALPHABET)}
    encoded = np.asarray([[alphabet[c] for c in row] for row in rows], dtype=np.int32)
    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()
    settings = tf.compat.v1.ConfigProto(
        device_count={"GPU": 0}, intra_op_parallelism_threads=4, inter_op_parallelism_threads=1
    )
    graph = tf.Graph()
    with graph.as_default(), tf.compat.v1.Session(graph=graph, config=settings) as session:
        tf.compat.v1.saved_model.loader.load(session, ["serve"], str(args.model))
        start = monotonic()
        predicted = session.run(
            {name: f"YYY_prob_{name}:0" for name in OUTPUT_BINS},
            feed_dict={
                "input/XXX_nrow:0": len(rows),
                "input/XXX_ncol:0": len(sequence),
                "input/XXX_msa:0": encoded,
            },
        )
        elapsed = monotonic() - start
    for name, values in predicted.items():
        if (
            values.shape != (len(sequence), len(sequence), OUTPUT_BINS[name])
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid result from trRosetta {name} head")
    args.output.mkdir()
    packet = args.output / "distributions.npz"
    np.savez_compressed(packet, **predicted)
    receipt = {
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "sequence_sha256": sha256(sequence.encode()).hexdigest(),
        "source_msa_sha256": msa_sha,
        "conditioned_msa_sha256": sha256("\n".join(rows).encode()).hexdigest(),
        "distributions_sha256": sha256(packet.read_bytes()).hexdigest(),
        "rows_used": len(rows),
        "eligible_rows": eligible_rows,
        "coordinate_outputs": 0,
        "inference_seconds": elapsed,
        "tensorflow": tf.__version__,
    }
    (args.output / "prediction.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Generated distance and angle distributions for {len(sequence)} residues")


if __name__ == "__main__":
    main()
