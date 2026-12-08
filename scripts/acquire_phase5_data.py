"""Rebuild the Phase 5 Rama histogram and exact Miyazawa–Jernigan contact data."""

import argparse
import gzip
import hashlib
import json
import math
import re
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".local/evidence/phase-05/source"
DATA = ROOT / "src/proteinlab/engine/data"
LOCAL = ROOT / ".local/science"
MJ_ORDER = "CMFILVWYAGTSNQDEHRKP"
MJ_SOURCE_SHA = "8c9b9b0e7b7937b4674585b25f3f9370499f219b2583b1204fc9a0a5f06b1671"
MJ_TABLE_SHA = "a2d7ad24f8116f953aa834903cb7372faf9a4a1d0cf616d50d91352e5f6bf6f6"
MJ_PAPER_SHA = "6e6a1b6a49ec50c65fa60c37f15f2e3c2aa73cdc695b47ba9b1696616ce339cc"
MJ_PAPER = "https://www.sanzo.org/~miyazawa/publications/publications/96_J.Mol.Biol.256_623-644/fulltext.pdf"
MJ_DATA = "https://www.genome.jp/ftp/db/community/aaindex/aaindex3"
RAMA_SOURCE_SHA = "e7190f8f83bc782282092b461ee3100dd62158e746ce1925187abebb9b33055e"
RAMA_NAME = "top2018mc_measures.jsonl.gz"
RAMA_DATA = "https://zenodo.org/records/19040026/files/top2018mc_measures.jsonl.gz?download=1"
RAMA_CATEGORIES = ("general", "gly", "ileval", "prepro", "transpro", "cispro")
DEGREES = 10
BINS = 360 // DEGREES
REFERENCE_EXAMPLES = {"1uao", "1l2y", "1vii"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_asset(name: str, url: str, expected: str, download: bool, source: Path = SOURCE) -> Path:
    path = source / name
    if not path.exists() and download:
        source.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            with urlopen(url, timeout=90) as response, temporary.open("wb") as output:
                while data := response.read(1024 * 1024):
                    output.write(data)
            if file_sha(temporary) != expected:
                raise ValueError(f"Source hash mismatch: {name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if not path.exists() or file_sha(path) != expected:
        raise ValueError(
            f"Required source {name} is missing or changed; obtain the pinned upstream file"
        )
    return path


def mj_table(path: Path) -> bytes:
    block = next(
        block
        for block in path.read_text().split("//")
        if block.strip().startswith("H MIYS960101\n")
    )
    lines = block.strip().splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("M rows"))
    ordering = re.fullmatch(r"M rows = ([A-Z]+), cols = ([A-Z]+)", lines[start])
    if ordering is None or ordering[1] != ordering[2] or set(ordering[1]) != set(MJ_ORDER):
        raise ValueError("Missing AAindex MIYS960101 ordering")
    triangular = [line.split() for line in lines[start + 1 :]]
    if [len(row) for row in triangular] != list(range(1, 21)):
        raise ValueError("Invalid AAindex lower triangle")
    table = {}
    for index, row in enumerate(triangular):
        for column, value in enumerate(row):
            i, j = ordering[1][index], ordering[1][column]
            table[i, j] = table[j, i] = int(Decimal(value) * 100)
    values = [table[i, j] for index, i in enumerate(MJ_ORDER) for j in MJ_ORDER[index:]]
    payload = json.dumps(values, separators=(",", ":")).encode()
    if sha(payload) != MJ_TABLE_SHA:
        raise ValueError("AAindex energies diverge from the independently verified paper Table 3")
    return payload


def rama_histograms(path: Path) -> tuple[bytes, dict]:
    counts = {category: np.zeros((BINS, BINS), dtype=np.int64) for category in RAMA_CATEGORIES}
    read = masked = excluded = 0
    with gzip.open(path, "rb") as source:
        for line in source:
            record = json.loads(line)
            read += 1
            filename = Path(record["file"]).name.lower()
            if filename[:4] in REFERENCE_EXAMPLES:
                excluded += 1
                continue
            phi, psi, label = record["phi"], record["psi"], record["rama_category"]
            if phi is None or psi is None or label is None:
                masked += 1
                continue
            category = label.lower()
            if category not in counts or not math.isfinite(phi) or not math.isfinite(psi):
                raise ValueError(f"Unexpected category or angle on source row {read}")
            x, y = (int(((angle + 180) % 360) / DEGREES) for angle in (phi, psi))
            counts[category][x, y] += 1
    totals = {category: int(grid.sum()) for category, grid in counts.items()}
    if read != masked + excluded + sum(totals.values()) or min(totals.values()) == 0:
        raise ValueError("Incomplete empirical torsion histogram")
    payload = {
        "grid_degrees": DEGREES,
        "counts": {category: grid.tolist() for category, grid in counts.items()},
    }
    compressed = BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(payload, separators=(",", ":")).encode())
    return compressed.getvalue(), {
        "rows": read,
        "masked": masked,
        "examples_excluded": excluded,
        "category_counts": totals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="retrieve missing pinned raw inputs"
    )
    parser.add_argument(
        "--mj-only",
        action="store_true",
        help="install local MJ parameters using the bundled Rama counts",
    )
    args = parser.parse_args()
    mj_source = LOCAL / "source" if args.mj_only else SOURCE
    mj = mj_table(raw_asset("aaindex3", MJ_DATA, MJ_SOURCE_SHA, args.download, mj_source))
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "mj1996-table3.json").write_bytes(mj)
    if args.mj_only:
        print(f"Installed local MIYS960101 parameters with SHA-256 {sha(mj)}")
        return
    rama, stats = rama_histograms(raw_asset(RAMA_NAME, RAMA_DATA, RAMA_SOURCE_SHA, args.download))
    (DATA / "rama-top2018-counts.json.gz").write_bytes(rama)
    sources = {
        "miyazawa_jernigan": {
            "source_url": MJ_DATA,
            "source_sha256": MJ_SOURCE_SHA,
            "paper_url": MJ_PAPER,
            "paper_sha256": MJ_PAPER_SHA,
            "accession": "MIYS960101",
            "artifact_sha256": sha(mj),
            "order": MJ_ORDER,
            "entries": 210,
            "units": "RT",
        },
        "rama_density": {
            "source_url": RAMA_DATA,
            "source_sha256": RAMA_SOURCE_SHA,
            "doi": "10.5281/zenodo.19040026",
            "license": "CC-BY-4.0",
            "artifact_sha256": sha(rama),
            **stats,
        },
    }
    (DATA / "energy-sources.json").write_text(json.dumps(sources, sort_keys=True, indent=2) + "\n")
    print(json.dumps(sources, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
