"""Prepare a pinned, local HHsearch library from RCSB experimental PDB files."""

import argparse
import json
import re
import subprocess
from datetime import date
from hashlib import sha256
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.scientific_storage import require_scientific_storage, scientific_asset

LIBRARY_VERSION = "rcsb-small-domain-demo-v1"
TEMPLATES = {
    "1fex_A": "f4cffdaa495e82c71696e8a32f30ba5f8ca4d9628d15987d344b43ddc6dd0bac",
    "1pga_A": "908f8dbf3bb7567f36eec4683eb8cfab5ac0c011dfee1b9c940cab7f482bc841",
    "1yrf_A": "44045e20708f4702f2eef490638ea3e5521f2c72d653b5e90f0958207619367d",
    "2igd_A": "ad7ec5336e2d0d3a11277f1abc3d3680b9ed22cde74d07aefbe7063359b527c5",
    "2jof_A": "2cb2ebc097abed3cd5004c6d5056e1e8e2a47bc9e7f36433bbfcbfe9cf124332",
    "2ptl_A": "f56503afc7c574490c59a62eecc3fd0ebf722139ffa7590066bde29124ca6278",
    "2rvd_A": "616f6d21a4c97d9192df9ee39a07b3c8898e9f79ac17990bef4445da5a7e71a4",
}


def prepare_chain(source: Path, chain_id: str, output: Path) -> str:
    chain = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(source.stem, source)[0][chain_id]
    residues = [site for site in chain if site.id[0] == " "]
    sequence = "".join(seq1(site.resname) for site in residues)
    if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", sequence):
        raise ValueError(f"{source.stem} chain {chain_id} has a nonstandard residue")
    lines = []
    for index, site in enumerate(residues, 1):
        for name in ("N", "CA", "C", "O"):
            atom = site[name]
            if atom.is_disordered():
                atom = min(atom.disordered_get_list(), key=lambda a: (-a.occupancy, a.altloc))
            x, y, z = atom.coord
            atom_name = f" {name:<3}"
            lines.append(
                f"ATOM  {len(lines) + 1:5d} {atom_name} {site.resname:>3} A{index:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{atom.bfactor:6.2f}          "
                f"{atom.element:>2}\n"
            )
    output.write_text("".join(lines) + "TER\nEND\n", encoding="ascii")
    return sequence


def prepare_library(
    hhsuite: Path,
    raw: Path,
    destination: Path,
    *,
    version: str = LIBRARY_VERSION,
    source_hashes: dict[str, str] = TEMPLATES,
    release_dates: dict[str, str] | None = None,
) -> None:
    require_scientific_storage(hhsuite, raw, destination)
    if (
        not version
        or not source_hashes
        or (release_dates is not None and release_dates.keys() != source_hashes.keys())
    ):
        raise ValueError("A template set must include a version and complete source metadata")
    for identifier, digest in source_hashes.items():
        if not re.fullmatch(r"[0-9][a-z0-9]{3}_[A-Za-z0-9]", identifier):
            raise ValueError(f"Invalid template identifier: {identifier}")
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid source checksum for {identifier}")
        if release_dates is not None:
            date.fromisoformat(release_dates[identifier])
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory)
        library = staging / "library"
        coordinates = library / "coordinates"
        coordinates.mkdir(parents=True)
        alignments = staging / "alignments"
        profiles = staging / "profiles"
        alignments.mkdir()
        profiles.mkdir()
        templates = {}
        for identifier, expected in source_hashes.items():
            pdb_id, chain_id = identifier.split("_")
            source = raw / f"{pdb_id.upper()}.pdb"
            url = f"https://files.rcsb.org/download/{source.name}"
            if source.is_file():
                content = source.read_bytes()
            else:
                with urlopen(url, timeout=30) as response:
                    content = response.read()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Source checksum mismatch for {source.name}")
            if not source.is_file():
                source.write_bytes(content)
            coordinate_file = coordinates / f"{identifier}.pdb"
            sequence = prepare_chain(source, chain_id, coordinate_file)
            alignment = alignments / identifier
            alignment.write_text(f">{identifier}\n{sequence}\n", encoding="ascii")
            profile = profiles / identifier
            subprocess.run(
                [hhsuite / "bin/hhmake", "-i", alignment, "-o", profile, "-v", "0"],
                check=True,
            )
            # The command and timestamp in the native HHM header are informational.
            profile.write_text(
                "".join(
                    line
                    for line in profile.read_text(encoding="ascii").splitlines(keepends=True)
                    if not line.startswith(("COM   ", "DATE  "))
                ),
                encoding="ascii",
            )
            templates[identifier] = {
                "source_url": url,
                "source_sha256": expected,
                "author_chain_id": chain_id,
                "model_index": 0,
                "sequence": sequence,
                "coordinate_sha256": sha256(coordinate_file.read_bytes()).hexdigest(),
            }
            if release_dates is not None:
                templates[identifier]["release_date"] = release_dates[identifier]
        for extension, records in (("hhm", profiles), ("a3m", alignments)):
            subprocess.run(
                [
                    hhsuite / "bin/ffindex_build",
                    "-s",
                    library / f"templates_{extension}.ffdata",
                    library / f"templates_{extension}.ffindex",
                    *sorted(source_hashes),
                ],
                cwd=records,
                check=True,
            )
        subprocess.run(
            [
                hhsuite / "bin/cstranslate",
                "-A",
                hhsuite / "data/cs219.lib",
                "-D",
                hhsuite / "data/context_data.lib",
                "-x",
                "0.3",
                "-c",
                "4",
                "--ffindex",
                "-i",
                library / "templates_a3m",
                "-o",
                library / "templates_cs219",
                "-I",
                "a3m",
                "-b",
            ],
            env={**environ, "OMP_NUM_THREADS": "1"},
            check=True,
        )
        files = {
            file.name: sha256(file.read_bytes()).hexdigest()
            for file in sorted(library.glob("templates_*"))
        }
        manifest = {"version": version, "files": files, "templates": templates}
        (library / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii"
        )
        library.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hhsuite",
        type=Path,
        default=scientific_asset("backend/engines/rosettacm/install/hhsuite"),
    )
    parser.add_argument(
        "--raw", type=Path, default=scientific_asset("backend/scientific_data/rosettacm/raw")
    )
    parser.add_argument(
        "--output", type=Path, default=scientific_asset("backend/scientific_data/rosettacm/library")
    )
    parser.add_argument(
        "--template-set", type=Path, help="JSON with a version and pinned template sources"
    )
    args = parser.parse_args()
    require_scientific_storage(args.hhsuite, args.raw, args.output)
    hhsuite, raw, output = args.hhsuite.resolve(), args.raw.resolve(), args.output.resolve()
    if args.template_set is None:
        prepare_library(hhsuite, raw, output)
    else:
        selection = json.loads(args.template_set.read_bytes())
        templates = selection["templates"]
        prepare_library(
            hhsuite,
            raw,
            output,
            version=selection["version"],
            source_hashes={
                identifier: record["source_sha256"] for identifier, record in templates.items()
            },
            release_dates={
                identifier: record["release_date"] for identifier, record in templates.items()
            },
        )


if __name__ == "__main__":
    main()
