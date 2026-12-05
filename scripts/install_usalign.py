#!/usr/bin/env python3
"""Build the pinned official TM-score oracle without system installation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

COMMIT = "23f14ffcf8647f2dc1c0e01043db3a7f3a661c28"
ARCHIVE_SHA256 = "2d485ac1e10ce04ce78372d4c7ea9b59567cffe3fa0463882b17bd71e9f79765"
URL = f"https://codeload.github.com/pylelab/USalign/tar.gz/{COMMIT}"
MAX_BYTES = 32 * 1024 * 1024


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Previously downloaded pinned source archive")
    parser.add_argument("--output", type=Path, default=Path(".local/tools/USalign"))
    args = parser.parse_args()
    output = args.output.resolve()
    receipt = output.with_suffix(".json")
    if output.exists():
        metadata = json.loads(receipt.read_text())
        if metadata["source_commit"] != COMMIT or metadata["binary_sha256"] != digest(output):
            raise SystemExit("Existing executable does not match its pinned installation receipt")
        print(f"Verified existing {output}")
        return
    compiler = shutil.which("g++")
    if compiler is None:
        raise SystemExit(
            "g++ is required; install the host C++ compiler before running this command"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="usalign-build-", dir=output.parent) as directory:
        work = Path(directory)
        archive = work / "source.tar.gz"
        if args.archive is not None:
            if args.archive.stat().st_size > MAX_BYTES:
                raise SystemExit("Source archive exceeds the supported bound")
            shutil.copyfile(args.archive, archive)
        else:
            with urlopen(URL, timeout=30) as response:
                payload = response.read(MAX_BYTES + 1)
            if len(payload) > MAX_BYTES:
                raise SystemExit("Source download exceeds the supported bound")
            archive.write_bytes(payload)
        if digest(archive) != ARCHIVE_SHA256:
            raise SystemExit("Pinned US-align source archive checksum mismatch")
        with tarfile.open(archive) as source:
            source.extractall(work / "source", filter="data")
        root = work / "source" / f"USalign-{COMMIT}"
        binary = work / "USalign"
        subprocess.run(
            [compiler, "-O3", "-std=c++11", str(root / "USalign.cpp"), "-o", str(binary)],
            check=True,
            timeout=180,
        )
        version = subprocess.run(
            [str(binary), "-h"], capture_output=True, text=True, check=False, timeout=5
        ).stdout
        if "US-align (Version 20261019)" not in version:
            raise SystemExit("Built executable does not report the pinned version")
        compiler_version = subprocess.run(
            [compiler, "--version"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.splitlines()[0]
        metadata = {
            "source_url": URL,
            "source_commit": COMMIT,
            "source_archive_sha256": ARCHIVE_SHA256,
            "binary_sha256": digest(binary),
            "compiler": compiler_version,
            "flags": ["-O3", "-std=c++11"],
            "version": "20261019",
        }
        # The upstream permission notice must accompany the executable.
        shutil.copyfile(root / "LICENSE", output.with_suffix(".LICENSE"))
        os.replace(binary, output)
        receipt.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
