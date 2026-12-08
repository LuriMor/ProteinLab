"""Read-only Google Drive assets with a bounded, checksum-verified block cache.

The mount is an infrastructure adapter: numerical algorithms still read normal
paths. Only public raw files are supported. It never uploads or changes Drive.
"""

import errno
import json
import os
import posixpath
import re
import stat
from collections import OrderedDict
from hashlib import sha256
from pathlib import PurePosixPath
from threading import Lock
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SCHEMA = "proteinlab-drive-assets-v1"
BLOCK_BYTES = 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_READ_BYTES = 8 * 1024 * 1024


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def public_range(file_id: str, start: int, length: int, total: int) -> bytes:
    """Reject login pages, ignored byte ranges and incomplete responses.

    An optional API key uses Google's documented media endpoint. Otherwise use
    the public download endpoint. No account credentials are read or requested.
    """
    key = os.environ.get("PROTEINLAB_DRIVE_API_KEY")
    if key:
        url = f"https://www.googleapis.com/drive/v3/files/{file_id}?" + urlencode(
            {"alt": "media", "key": key}
        )
    else:
        url = "https://drive.usercontent.google.com/download?" + urlencode(
            {"id": file_id, "export": "download", "confirm": "t"}
        )
    request = Request(
        url,
        headers={"Range": f"bytes={start}-{start + length - 1}", "Accept-Encoding": "identity"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            expected = f"bytes {start}-{start + length - 1}/{total}"
            if response.status == 206:
                if response.headers.get("Content-Range") != expected:
                    raise OSError(errno.EIO, "Drive returned an unexpected byte range")
            elif response.status != 200 or start != 0 or length != total:
                raise OSError(errno.EIO, "Drive did not honor the bounded byte-range request")
            data = response.read(length + 1)
    except URLError as error:
        raise OSError(errno.EIO, "Drive download failed; check public download access") from error
    if len(data) != length:
        raise OSError(errno.EIO, "Drive returned an incomplete or oversized block")
    return data


class DriveAssets:
    """Immutable indexed tree. Metadata is resident; payload cache is bounded."""

    def __init__(self, raw: bytes, cache_bytes: int = 64 * BLOCK_BYTES):
        if len(raw) > MAX_INDEX_BYTES:
            raise ValueError("Drive asset index exceeds 64 MiB")
        doc = json.loads(raw)
        if doc.get("schema") != SCHEMA or doc.get("block_bytes") != BLOCK_BYTES:
            raise ValueError("Unsupported Drive asset index")
        if type(cache_bytes) is not int or not BLOCK_BYTES <= cache_bytes <= 512 * BLOCK_BYTES:
            raise ValueError("Drive cache must be between 1 and 512 MiB")
        files = doc.get("files")
        if not isinstance(files, dict) or len(files) > 200_000:
            raise ValueError("Invalid Drive asset file table")
        self.files = {}
        self.directories = {"/": set()}
        self.cache_bytes = cache_bytes
        self.cached_bytes = 0
        self.cache = OrderedDict()
        self.lock = Lock()
        for name, row in files.items():
            path = PurePosixPath(name)
            if (
                not name
                or path.is_absolute()
                or ".." in path.parts
                or str(path) != name
                or "\x00" in name
                or not isinstance(row, dict)
            ):
                raise ValueError("Drive index contains an unsafe path")
            if "symlink" in row:
                target = row["symlink"]
                if not isinstance(target, str) or not target or "\x00" in target:
                    raise ValueError("Invalid Drive symlink")
                resolved = posixpath.normpath(posixpath.join(str(path.parent), target))
                if target.startswith("/") or resolved == ".." or resolved.startswith("../"):
                    raise ValueError("Drive symlink escapes the asset tree")
            else:
                size, blocks = row.get("size"), row.get("blocks")
                if (
                    not re.fullmatch(r"[A-Za-z0-9_-]{10,200}", str(row.get("file_id", "")))
                    or type(size) is not int
                    or size < 0
                    or not _digest(row.get("sha256"))
                    or not isinstance(blocks, list)
                    or len(blocks) != (size + BLOCK_BYTES - 1) // BLOCK_BYTES
                    or not all(_digest(value) for value in blocks)
                    or type(row.get("mode")) is not int
                    or row["mode"] & ~0o777
                ):
                    raise ValueError(f"Invalid Drive file record: {name}")
            absolute = "/" + name
            self.files[absolute] = row
            for parent in path.parents:
                self.directories.setdefault("/" + str(parent) if str(parent) != "." else "/", set())
            for child in (path, *path.parents):
                if str(child) == ".":
                    continue
                parent = "/" + str(child.parent) if str(child.parent) != "." else "/"
                self.directories[parent].add(child.name)
        if self.files.keys() & self.directories.keys():
            raise ValueError("Drive index treats a file as a directory")

    def getattr(self, path: str, fh=None) -> dict:
        result = {"st_uid": os.getuid(), "st_gid": os.getgid(), "st_nlink": 1}
        if path in self.directories:
            return {**result, "st_mode": stat.S_IFDIR | 0o555, "st_nlink": 2, "st_size": 0}
        row = self.files.get(path)
        if row is None:
            raise OSError(errno.ENOENT, "Asset absent from Drive index")
        if "symlink" in row:
            return {**result, "st_mode": stat.S_IFLNK | 0o777, "st_size": len(row["symlink"])}
        return {**result, "st_mode": stat.S_IFREG | (row["mode"] & 0o555), "st_size": row["size"]}

    def readdir(self, path: str, fh=None) -> list[str]:
        if path not in self.directories:
            raise OSError(errno.ENOTDIR, "Asset is not a directory")
        return [".", "..", *sorted(self.directories[path])]

    def readlink(self, path: str) -> str:
        self.getattr(path)
        if "symlink" not in self.files.get(path, {}):
            raise OSError(errno.EINVAL, "Asset is not a symlink")
        return self.files[path]["symlink"]

    def access(self, path: str, mode: int) -> int:
        info = self.getattr(path)
        if mode & os.W_OK:
            raise OSError(errno.EROFS, "Drive assets are read-only")
        if mode & os.X_OK and not info["st_mode"] & 0o111:
            raise OSError(errno.EACCES, "Asset is not executable")
        return 0

    def open(self, path: str, flags: int) -> int:
        self.getattr(path)
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND | os.O_CREAT):
            raise OSError(errno.EROFS, "Drive assets are read-only")
        return 0

    def read(self, path: str, size: int, offset: int, fh=None) -> bytes:
        self.getattr(path)
        row = self.files.get(path, {})
        if "size" not in row or offset < 0 or not 0 <= size <= MAX_READ_BYTES:
            raise OSError(errno.EINVAL, "Invalid Drive asset read")
        end = min(offset + size, row["size"])
        if offset >= end:
            return b""
        result = bytearray()
        # Serialize misses so simultaneous native reads cannot grow in-flight RAM unboundedly.
        with self.lock:
            for block in range(offset // BLOCK_BYTES, (end - 1) // BLOCK_BYTES + 1):
                key = (path, block)
                data = self.cache.pop(key, None)
                if data is None:
                    start = block * BLOCK_BYTES
                    length = min(BLOCK_BYTES, row["size"] - start)
                    data = public_range(row["file_id"], start, length, row["size"])
                    if sha256(data).hexdigest() != row["blocks"][block]:
                        raise OSError(errno.EIO, "Drive asset block checksum mismatch")
                    while self.cached_bytes + len(data) > self.cache_bytes:
                        _, old = self.cache.popitem(last=False)
                        self.cached_bytes -= len(old)
                    self.cached_bytes += len(data)
                self.cache[key] = data
                start = block * BLOCK_BYTES
                result.extend(data[max(0, offset - start) : min(len(data), end - start)])
        return bytes(result)


def mount(assets: DriveAssets, destination: str) -> None:
    """Import the optional FUSE adapter only in the separate mount process."""
    try:
        from mfusepy import FUSE, Operations
    except ImportError as error:
        raise RuntimeError("Install scripts/requirements-drive.txt for the Drive mount") from error

    class ReadOnlyDrive(Operations):
        getattr = assets.getattr
        readdir = assets.readdir
        readlink = assets.readlink
        access = assets.access
        open = assets.open
        read = assets.read

        def init_with_config(self, connection, config):
            if connection is not None:
                connection.max_readahead = 0

    FUSE(
        ReadOnlyDrive(),
        destination,
        foreground=True,
        ro=True,
        nothreads=True,
        fsname="proteinlab-drive",
        attr_timeout=60,
        entry_timeout=60,
    )
