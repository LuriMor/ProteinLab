#!/usr/bin/env python3
"""Reassemble downloaded private Drive parts, verifying original byte identity."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path


def restore(asset: dict, parts: Path, destination: Path) -> Path:
    if asset.get("status") != "complete":
        raise ValueError("Only fully verified original assets can be restored")
    name = asset["name"]
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Invalid backup filename")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / name
    temporary = output.with_name(output.name + ".restoring")
    if output.exists():
        raise FileExistsError(output)
    full = hashlib.sha256()
    offset = 0
    # Exclusive creation also protects an interrupted restoration from overwrite.
    with temporary.open("xb") as target:
        try:
            for ordinal, part in enumerate(asset["parts"]):
                if part["ordinal"] != ordinal or part["offset"] != offset:
                    raise ValueError("Backup parts are not contiguous and ordered")
                source = parts / f"ProteinLab-E-recovery-{name}.part{ordinal:04d}"
                digest = hashlib.sha256()
                count = 0
                with source.open("rb") as stream:
                    while data := stream.read(1024 * 1024):
                        count += len(data)
                        if count > part["bytes"]:
                            raise ValueError(f"Oversized backup part: {source.name}")
                        target.write(data)
                        full.update(data)
                        digest.update(data)
                if count != part["bytes"] or digest.hexdigest() != part["sha256"]:
                    raise ValueError(f"Backup part failed SHA-256 verification: {source.name}")
                offset += count
            if offset != asset["bytes"] or full.hexdigest() != asset["expected_sha256"]:
                raise ValueError("Restored original failed length or SHA-256 verification")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    # Link instead of replace: an output created concurrently must not be overwritten.
    output.hardlink_to(temporary)
    temporary.unlink()
    return output


def expand(archive: Path, specification: dict, destination: Path) -> Path:
    if specification.get("codec") != "raw-deflate":
        raise ValueError("This asset does not declare a raw-DEFLATE member")
    relative = Path(specification["relative_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Expanded member must have a contained relative path")
    output = destination / relative
    if not output.resolve().is_relative_to(destination.resolve()):
        raise ValueError("Expanded member escapes through a symlink")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_name(output.name + ".restoring")
    decoder, digest, size = zlib.decompressobj(-15), hashlib.sha256(), 0
    with archive.open("rb") as source, temporary.open("xb") as target:
        try:
            while compressed := source.read(1024 * 1024):
                pending = compressed
                while pending:
                    data = decoder.decompress(pending, 8 * 1024 * 1024)
                    pending = decoder.unconsumed_tail
                    size += len(data)
                    if size > specification["expanded_bytes"]:
                        raise ValueError("Expanded member exceeds its original size")
                    digest.update(data)
                    target.write(data)
            if (not decoder.eof or decoder.unused_data
                    or size != specification["expanded_bytes"]
                    or digest.hexdigest() != specification["expanded_sha256"]):
                raise ValueError("Expanded original failed stream, length or SHA-256 verification")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    output.hardlink_to(temporary)
    temporary.unlink()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--list", action="store_true", help="Show completed and blocked assets")
    parser.add_argument("--asset", help="Exact original filename from the backup index")
    parser.add_argument("--parts", type=Path, help="Folder containing parts downloaded from Drive")
    parser.add_argument("--output", type=Path, help="Destination on healthy storage")
    parser.add_argument("--expand", action="store_true", help="Also recover the verified native member")
    args = parser.parse_args()
    index = json.loads(args.index.read_bytes())
    if index.get("schema") != "proteinlab-e-drive-recovery-v1":
        raise ValueError("Unknown backup index schema")
    if args.list:
        for asset in index["assets"]:
            print(asset["status"], asset["name"], asset.get("error", ""))
        return
    if not args.asset or not args.parts or not args.output:
        parser.error("Restoring requires --asset, --parts and --output")
    asset = next((row for row in index["assets"] if row["name"] == args.asset), None)
    if asset is None:
        raise ValueError("Asset absent from the backup index")
    archive = restore(asset, args.parts, args.output)
    print(archive)
    if args.expand:
        print(expand(archive, asset.get("restoration", {}), args.output))


if __name__ == "__main__":
    main()
