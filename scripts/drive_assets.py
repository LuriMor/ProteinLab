#!/usr/bin/env python3
"""Index and mount public scientific assets without retaining full downloads."""

import argparse
import json
import os
import stat
from hashlib import sha256
from pathlib import Path

from proteinlab.drive_assets import BLOCK_BYTES, MAX_INDEX_BYTES, SCHEMA, DriveAssets, mount


def ram_destination(path: Path) -> Path:
    path = path.absolute()
    if not path.resolve().is_relative_to(Path("/dev/shm")):
        raise ValueError("New Drive staging and mount paths must be under /dev/shm")
    return path


def build_index(source: Path, mapping: dict) -> bytes:
    """Map explicit relative source paths to already-uploaded Drive file IDs.

    This reads existing assets only. It does not acquire or publish third-party
    dependencies. Symlinks remain index metadata and are never dereferenced.
    """
    source = source.resolve()
    files = {}
    for name, file_id in mapping.items():
        relative = Path(name)
        if not name or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Source mapping paths must be relative and contained")
        path = source / relative
        if not path.parent.resolve().is_relative_to(source):
            raise ValueError("Source mapping escapes through a symlink directory")
        if path.is_symlink():
            files[name] = {"symlink": os.readlink(path)}
            continue
        digest, blocks, size = sha256(), [], 0
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Source is not a regular file: {name}")
        with path.open("rb") as stream:
            while block := stream.read(BLOCK_BYTES):
                digest.update(block)
                blocks.append(sha256(block).hexdigest())
                size += len(block)
        after = path.stat()
        if size != before.st_size or any(
            getattr(before, field) != getattr(after, field)
            for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ):
            raise ValueError(f"Source changed while indexing: {name}")
        files[name] = {
            "file_id": file_id,
            "size": size,
            "mode": before.st_mode & 0o777,
            "sha256": digest.hexdigest(),
            "blocks": blocks,
        }
    raw = (
        json.dumps({"schema": SCHEMA, "block_bytes": BLOCK_BYTES, "files": files}, indent=2) + "\n"
    ).encode()
    DriveAssets(raw)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("index", help="Build a checksum index of existing uploaded files")
    create.add_argument("--source", type=Path, required=True)
    create.add_argument(
        "--mapping", type=Path, required=True, help="JSON: relative path -> Drive ID"
    )
    create.add_argument("--output", type=Path, required=True)
    mounted = commands.add_parser("mount", help="Serve public Drive assets as read-only paths")
    mounted.add_argument("--index", type=Path, required=True)
    mounted.add_argument("--sha256", required=True, help="Expected SHA-256 of the whole index")
    mounted.add_argument(
        "--mountpoint", type=Path, default=Path("/dev/shm/proteinlab-drive-assets")
    )
    mounted.add_argument("--cache-mib", type=int, default=64)
    args = parser.parse_args()
    if args.command == "index":
        output = ram_destination(args.output)
        raw = build_index(args.source, json.loads(args.mapping.read_bytes()))
        with output.open("xb") as stream:
            stream.write(raw)
        print(f"{sha256(raw).hexdigest()}  {output}")
    else:
        with args.index.open("rb") as stream:
            raw = stream.read(MAX_INDEX_BYTES + 1)
        if sha256(raw).hexdigest() != args.sha256:
            raise ValueError("Drive index differs from its pinned SHA-256")
        assets = DriveAssets(raw, cache_bytes=args.cache_mib * BLOCK_BYTES)
        target = ram_destination(args.mountpoint)
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        if target.is_mount() or any(target.iterdir()):
            raise ValueError("Drive mountpoint must be empty and unmounted")
        mount(assets, str(target))


if __name__ == "__main__":
    main()
