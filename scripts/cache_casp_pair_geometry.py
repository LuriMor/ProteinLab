#!/usr/bin/env python3
"""Index one externally inferred trRosetta geometry packet on scientific storage."""

import argparse
from hashlib import sha256
from pathlib import Path

from proteinlab.engine.casp.pair_geometry_cache import DEFAULT_INDEX, register_pair_geometry
from proteinlab.engine.contracts import normalize_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--alignment", type=Path, help="Exact-query search-profile A3M")
    parser.add_argument("--secondary", type=Path, help="Sequence-only secondary-structure SS2")
    parser.add_argument("--fragments", type=Path, help="Screened empirical torsion library")
    parser.add_argument("--fragment-metric", type=Path, help="Screened fused distance restraints")
    args = parser.parse_args()
    packet, receipt, index = (path.resolve() for path in (args.packet, args.receipt, args.index))
    lines = args.fasta.read_text().splitlines()
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        raise ValueError("Expected one query in the FASTA file")
    sequence = normalize_sequence("".join(lines[1:]))
    if not 4 <= len(sequence) <= 128:
        raise ValueError("Expected a ProteinLab-CASP sequence from 4 to 128 residues")
    preparation = {
        name: path.resolve()
        for name, path in (
            ("alignment", args.alignment),
            ("secondary", args.secondary),
            ("fragment", args.fragments),
            ("fragment_metric", args.fragment_metric),
        )
        if path is not None
    }
    count = register_pair_geometry(sequence, packet, receipt, index, **preparation)
    print(f"Indexed {count} learned geometry pairs for {sha256(sequence.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
