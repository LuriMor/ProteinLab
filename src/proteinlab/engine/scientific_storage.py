"""Require the migrated E: volume before creating scientific data or scratch files."""

from os import major, minor
from pathlib import Path

SCIENTIFIC_MOUNT = Path("/mnt/proteinlab-ssd")
WINDOWS_DRIVE = Path("/mnt/e")
BACKING_IMAGE = WINDOWS_DRIVE / "ProteinLab/proteinlab-data.ext4"


def require_scientific_storage(*paths: Path) -> None:
    if not WINDOWS_DRIVE.is_mount() or not SCIENTIFIC_MOUNT.is_mount():
        raise OSError("The ProteinLab scientific volume on E: is not mounted")
    device = SCIENTIFIC_MOUNT.stat().st_dev
    loop = Path(f"/sys/dev/block/{major(device)}:{minor(device)}/loop/backing_file")
    if not loop.is_file() or Path(loop.read_text().strip()) != BACKING_IMAGE:
        raise OSError("The mounted scientific volume does not use the ProteinLab E: image")
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(SCIENTIFIC_MOUNT):
            raise OSError(f"Scientific path is outside the E: volume: {path}")
        existing = next(item for item in (resolved, *resolved.parents) if item.exists())
        if existing.stat().st_dev != device:
            raise OSError(f"Scientific path is on another filesystem: {path}")


def native_scratch() -> Path:
    path = SCIENTIFIC_MOUNT / ".local/native-scratch"
    require_scientific_storage(path)
    path.mkdir(mode=0o700, exist_ok=True)
    return path
