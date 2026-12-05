"""Reproduce the bundled heavy-atom rotamer library from checksum-pinned primary data."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from math import atan2, cos, degrees, hypot, log, radians, sin, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/proteinlab/engine/data"
SOURCE = ROOT / ".local/evidence/phase-09/source"
COMPONENTS = dict(
    zip(
        "ACDEFGHIKLMNPQRSTVWY",
        (
            "ALA",
            "CYS",
            "ASP",
            "GLU",
            "PHE",
            "GLY",
            "HIS",
            "ILE",
            "LYS",
            "LEU",
            "MET",
            "ASN",
            "PRO",
            "GLN",
            "ARG",
            "SER",
            "THR",
            "VAL",
            "TRP",
            "TYR",
        ),
        strict=True,
    )
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source(
    root: Path, cohort: str, name: str, record: dict, download: bool
) -> tuple[tuple[str, str], bytes]:
    path = root / cohort / name
    if path.exists():
        content = path.read_bytes()
    elif download:
        with urlopen(record["url"], timeout=60) as response:
            content = response.read(record["bytes"] + 1)
    else:
        raise ValueError(f"Missing pinned source {path}. Run with --download.")
    if len(content) != record["bytes"] or _digest(content) != record["sha256"]:
        raise ValueError(f"Checksum mismatch for pinned source {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
            temporary.write(content)
            temporary.flush()
            Path(temporary.name).replace(path)
    return (cohort, name), content


def _observed_rotamers(
    data: str,
    residue: str,
    n_chi: int,
    definitions: str,
    examples: set[str],
) -> list[dict]:
    boundaries = []
    for name, first, second in re.findall(
        rf'^{residue} (\S+)="(\d+), (\d+)(?:,|")', definitions, re.MULTILINE
    ):
        boundaries.append((name, int(first), int(second)))
    if sorted((start, stop) for _, start, stop in boundaries) != (
        [(0, 120), (120, 240), (240, 360)] if residue == "cys" else [(0, 180), (180, 360)]
    ):
        raise ValueError(f"Unexpected or incomplete χ1 classification for {residue}")

    buckets = defaultdict(list)
    for row in csv.reader(StringIO(data)):
        if row[0].split()[0].lower() in examples:
            continue
        chi = float(row[3]) % 360
        label = next(name for name, start, stop in boundaries if start <= chi < stop)
        buckets[label].append(tuple(radians(float(value)) for value in row[3 : 3 + n_chi]))

    result = []
    for name, rows in sorted(buckets.items()):
        means, deviations = [], []
        for values in zip(*rows, strict=True):
            x = sum(map(cos, values)) / len(rows)
            y = sum(map(sin, values)) / len(rows)
            means.append(round(degrees(atan2(y, x)), 8))
            deviations.append(round(degrees(sqrt(-2 * log(hypot(x, y)))), 8))
        result.append(
            {"name": name, "count": len(rows), "mean_degrees": means, "sd_degrees": deviations}
        )
    return result


def _derive(records: dict[tuple[str, str], bytes], version: str, examples: set[str]) -> bytes:
    top = "top8000-central"
    patterns = records["cctbx", "sidechain_angles.props"].decode()
    definitions = records["cctbx", "rotamer_names.props"].decode()
    chain_list = csv.DictReader(
        StringIO(records[top, "Top8000_rotamer_pdb_chain_count.csv"].decode())
    )
    if any(row["pdb_id"].lower() in examples for row in chain_list):
        raise ValueError("A held-out example appears in the published central-value training list")
    entries = {}
    pro_geometry = {}
    for code, name in COMPONENTS.items():
        chi = [
            [atom.split(";")[0].strip() for atom in line.split(",")]
            for line in re.findall(
                rf'^{name.lower()}\.chi\d\s*=\s*"([^"]+)"', patterns, re.MULTILINE
            )
        ]
        groups = {"standard": []}
        entries[code] = {"chi_atoms": chi, "groups": groups}
        if not chi:
            continue
        for row in csv.DictReader(StringIO(records[top, f"{name}.csv"].decode())):
            if code == "P":
                pro_geometry[row["rotamer"]] = [
                    float(row[key]) for key in ("CA_CB_CG_mean", "CA_N_CD_mean")
                ]
            groups["standard"].append(
                {
                    "name": row["rotamer"],
                    "count": int(row["n"]),
                    "mean_degrees": [float(row[f"chi{i + 1}_mean"]) for i in range(len(chi))],
                    "sd_degrees": [float(row[f"chi{i + 1}_esd"]) for i in range(len(chi))],
                }
            )

    for code, group, filename, n_chi in (
        ("C", "standard", "rota8000-cys-noss.csv", 1),
        ("P", "trans", "rota8000-transpro.csv", 3),
        ("P", "cis", "rota8000-cispro.csv", 3),
    ):
        observed = _observed_rotamers(
            records[top, filename].decode(), COMPONENTS[code].lower(), n_chi, definitions, examples
        )
        if code == "P":
            for record in observed:
                record["proline_bond_angles_degrees"] = pro_geometry[record["name"]]
        entries[code]["groups"][group] = observed
    del entries["P"]["groups"]["standard"]
    payload = json.dumps(
        {"version": version, "residues": entries}, sort_keys=True, separators=(",", ":")
    )
    return (payload + "\n").encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="retrieve missing pinned originals")
    parser.add_argument("--source-dir", type=Path, default=SOURCE, help="source cache directory")
    args = parser.parse_args()
    manifest = json.loads((DATA / "atomic-rotamer-sources.json").read_bytes())
    table = manifest["derived"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloads = [
            pool.submit(_source, args.source_dir, cohort, name, record, args.download)
            for cohort, sources in manifest["sources"].items()
            for name, record in sources.items()
        ]
        originals = dict(work.result() for work in downloads)
    derived = _derive(originals, manifest["version"], set(manifest["examples_excluded"]))
    if (
        len(derived) != table["bytes"]
        or _digest(derived) != table["sha256"]
        or derived != (DATA / table["file"]).read_bytes()
    ):
        raise ValueError("The derived rotamer data differ from the pinned bundled file")
    print(f"Verified {len(originals)} original files and {table['file']} ({len(derived)} bytes).")


if __name__ == "__main__":
    main()
