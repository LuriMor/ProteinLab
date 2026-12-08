"""Random reads must be bounded, immutable and checksum verified before use."""

import errno
import json
import os
import runpy
from hashlib import sha256
from pathlib import Path

import pytest

from proteinlab import drive_assets as drive
from proteinlab.engine import scientific_storage as storage


def index(data, **extras):
    return json.dumps(
        {
            "schema": drive.SCHEMA,
            "block_bytes": drive.BLOCK_BYTES,
            "files": {
                "library/data": {
                    "file_id": "public_drive_file",
                    "size": len(data),
                    "mode": 0o644,
                    "sha256": sha256(data).hexdigest(),
                    "blocks": [
                        sha256(data[i : i + drive.BLOCK_BYTES]).hexdigest()
                        for i in range(0, len(data), drive.BLOCK_BYTES)
                    ],
                },
                **extras,
            },
        }
    ).encode()


def test_random_reads_eviction_and_no_full_download(monkeypatch):
    data = b"a" * drive.BLOCK_BYTES + b"b" * drive.BLOCK_BYTES + b"end"
    calls = []

    def fetch(file_id, start, length, total):
        calls.append((start, length))
        assert length <= drive.BLOCK_BYTES
        return data[start : start + length]

    monkeypatch.setattr(drive, "public_range", fetch)
    assets = drive.DriveAssets(index(data), cache_bytes=drive.BLOCK_BYTES)
    assert assets.read("/library/data", 5, drive.BLOCK_BYTES - 2) == b"aabbb"
    assert assets.cached_bytes == drive.BLOCK_BYTES
    assert assets.read("/library/data", 3, 2 * drive.BLOCK_BYTES) == b"end"
    assert assets.cached_bytes <= drive.BLOCK_BYTES
    assert assets.read("/library/data", 1, 2 * drive.BLOCK_BYTES) == b"e"
    assert len(calls) == 3  # repeat hits the RAM cache
    assert assets.read("/library/data", 5, len(data)) == b""
    assert assets.read("/library/data", 1, 0) == b"a"  # evicted block refetch
    assert len(calls) == 4


def test_corruption_never_reaches_engine_or_cache(monkeypatch):
    assets = drive.DriveAssets(index(b"actual"))
    monkeypatch.setattr(drive, "public_range", lambda *args: b"broken")
    with pytest.raises(OSError, match="checksum"):
        assets.read("/library/data", 6, 0)
    assert assets.cached_bytes == 0 and not assets.cache


@pytest.mark.parametrize(
    "name,row",
    [
        ("../escape", {"symlink": "target"}),
        ("/absolute", {"symlink": "target"}),
        ("bad//path", {"symlink": "target"}),
        ("library/link", {"symlink": "../../escape"}),
        ("library/link", {"symlink": "/absolute"}),
        ("library", {"symlink": "data"}),
    ],
)
def test_unsafe_manifest_paths_and_symlinks_rejected(name, row):
    with pytest.raises(ValueError):
        drive.DriveAssets(index(b"data", **{name: row}))


def test_read_only_permissions_and_relative_symlinks():
    assets = drive.DriveAssets(index(b"data", **{"bin/link": {"symlink": "../library/data"}}))
    assert assets.readdir("/") == [".", "..", "bin", "library"]
    assert assets.readlink("/bin/link") == "../library/data"
    assert assets.getattr("/library/data")["st_mode"] & 0o777 == 0o444
    for flag in (os.O_WRONLY, os.O_RDWR, os.O_TRUNC, os.O_CREAT):
        with pytest.raises(OSError) as error:
            assets.open("/library/data", flag)
        assert error.value.errno == errno.EROFS
    with pytest.raises(OSError):
        assets.access("/library/data", os.X_OK)


def test_range_responses_are_strict_and_reads_bounded(monkeypatch):
    class Response:
        status = 200

        def __init__(self):
            self.headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            assert size == 5
            return b"data"

    response = Response()
    monkeypatch.setattr(drive, "urlopen", lambda *args, **kwargs: response)
    assert drive.public_range("public_drive_file", 0, 4, 4) == b"data"
    with pytest.raises(OSError, match="byte-range"):
        drive.public_range("public_drive_file", 0, 4, 100)
    response.status = 206
    response.headers = {"Content-Range": "bytes 1-4/100"}
    with pytest.raises(OSError, match="unexpected byte range"):
        drive.public_range("public_drive_file", 0, 4, 100)
    response.headers = {"Content-Range": "bytes 0-3/100"}
    assert drive.public_range("public_drive_file", 0, 4, 100) == b"data"


def test_read_mount_is_separate_from_writable_scratch(tmp_path, monkeypatch):
    assets, scratch = tmp_path / "assets", tmp_path / "scratch"
    assets.mkdir()
    scratch.mkdir()
    (assets / "table").write_text("immutable")
    monkeypatch.setattr(storage, "SCIENTIFIC_READ_ROOT", assets)
    monkeypatch.setattr(storage, "STORAGE_OVERRIDE", str(scratch))
    monkeypatch.setattr(storage, "SCIENTIFIC_MOUNT", scratch)
    monkeypatch.setattr(type(assets), "is_mount", lambda self: self == assets)
    storage.require_scientific_assets(assets / "table")
    assert storage.scientific_asset("table") == assets / "table"
    with pytest.raises(OSError, match="outside"):
        storage.require_scientific_storage(assets / "table")
    storage.require_scientific_storage(scratch / "new-work")
    (assets / "escape").symlink_to(scratch / "new-work")
    with pytest.raises(OSError, match="escapes"):
        storage.require_scientific_assets(assets / "escape")
    monkeypatch.setattr(type(assets), "is_mount", lambda self: False)
    with pytest.raises(OSError, match="active absolute mount"):
        storage.require_scientific_assets(assets / "table")


def test_index_builder_preserves_executable_mode_and_symlinks(tmp_path):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/drive_assets.py"))
    binary = tmp_path / "binary"
    binary.write_bytes(b"executable bytes")
    binary.chmod(0o755)
    (tmp_path / "alias").symlink_to("binary")
    raw = script["build_index"](tmp_path, {"binary": "public_file_12345", "alias": None})
    assets = drive.DriveAssets(raw)
    assert assets.getattr("/binary")["st_mode"] & 0o777 == 0o555
    assert assets.readlink("/alias") == "binary"
    with pytest.raises(ValueError, match="relative"):
        script["build_index"](tmp_path, {"../outside": "public_file_12345"})
    with pytest.raises(ValueError, match="/dev/shm"):
        script["ram_destination"](Path("/tmp/proteinlab-drive-output"))


def test_hybrid_mount_bootstrap_rejects_a_changed_cloud_index(monkeypatch):
    import io

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/dev.py"))
    ensure = module["ensure_hybrid_assets"]
    monkeypatch.setitem(ensure.__globals__, "urlopen", lambda *a, **k: io.BytesIO(b"changed index"))
    settings = {
        "PROTEINLAB_CASP_DRIVE_INDEX_URL": "https://example.invalid/pinned-index",
        "PROTEINLAB_CASP_DRIVE_INDEX_SHA256": "0" * 64,
        "PROTEINLAB_CASP_PAIR_GEOMETRY_ROOT": "/dev/shm/proteinlab-bootstrap-test-unmounted",
    }
    with pytest.raises(RuntimeError, match="failed SHA-256 verification"):
        ensure(settings, {}, [])


def test_hybrid_read_mount_cannot_escape_its_declared_root(tmp_path, monkeypatch):
    from proteinlab.engine.casp import pair_geometry_cache

    root = tmp_path / "mounted"
    root.mkdir()
    (tmp_path / "outside").write_text("not an approved asset")
    (root / "escape").symlink_to(tmp_path / "outside")
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_ROOT", str(root))
    monkeypatch.setattr(type(root), "is_mount", lambda self: self == root)
    with pytest.raises(OSError, match="escapes"):
        pair_geometry_cache._read(root / "escape", 1024)
