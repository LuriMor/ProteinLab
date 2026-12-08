#!/usr/bin/env python3
"""Stage the verified original native QE assets without running an engine."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from proteinlab.engine.scientific_storage import require_scientific_storage, scientific_asset

ARCHIVE_SHA256 = "4a1245c7bdbd1854475f3908d697e9ab54e76dc7c147fc5c3e0dcde8407711ac"
MANIFEST_SHA256 = "1e5ddd6bf4f40aef675633aaabdefeb9d633ae7da7f9f9324f98bd3ab2a6b1fe"
INSTALL = scientific_asset("backend/engines/quark/install")
PREFIXES = tuple(
    f"C-QUARK-1.0/{name}/" for name in ("abs", "blast", "data", "PSSpred", "QUARKmod", "common")
)
FILES = {"C-QUARK-1.0/README.txt", "C-QUARK-1.0/bin/solve"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=INSTALL / "downloads/C-QUARK-1.0.tar.bz2",
    )
    parser.add_argument("--destination", type=Path, default=INSTALL)
    arguments = parser.parse_args()
    require_scientific_storage(arguments.archive, arguments.destination)
    if sha256(arguments.archive) != ARCHIVE_SHA256:
        raise SystemExit("Archive checksum does not match the official Git LFS release")
    with tarfile.open(arguments.archive, "r|bz2") as archive:
        for member in archive:
            if member.name.startswith(PREFIXES) or member.name in FILES:
                archive.extract(member, arguments.destination, filter="data")
    root = arguments.destination / "C-QUARK-1.0"
    assets = {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "asset-manifest.json"
    }
    payload = (json.dumps(assets, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256:
        raise SystemExit("Staged asset set differs from the verified original QE asset closure")
    (root / "asset-manifest.json").write_bytes(payload)
    print(f"Verified {len(assets)} original assets under {root}")
    print("Full original NR and fragment data are separate verified dependencies.")


if __name__ == "__main__":
    main()
