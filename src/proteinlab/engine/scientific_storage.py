"""Keep scientific assets and scratch on the configured storage filesystem."""

from os import ST_RDONLY, environ, major, minor, statvfs
from pathlib import Path

STORAGE_OVERRIDE = environ.get("PROTEINLAB_SCIENTIFIC_ROOT")
SCIENTIFIC_MOUNT = Path(STORAGE_OVERRIDE or "/mnt/proteinlab-ssd")
READ_OVERRIDE = environ.get("PROTEINLAB_SCIENTIFIC_READ_ROOT")
SCIENTIFIC_READ_ROOT = Path(READ_OVERRIDE) if READ_OVERRIDE else None
WINDOWS_DRIVE = Path("/mnt/e")
BACKING_IMAGE = WINDOWS_DRIVE / "ProteinLab/proteinlab-data.ext4"
PROJECT = Path(__file__).resolve().parents[3]


def scientific_asset(relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Scientific asset paths must be relative and contained")
    root = SCIENTIFIC_READ_ROOT or (SCIENTIFIC_MOUNT if STORAGE_OVERRIDE else PROJECT)
    return root / relative


def require_scientific_assets(*paths: Path) -> None:
    """Accept immutable assets from a read-only mount; scratch stays separate."""
    if SCIENTIFIC_READ_ROOT is None:
        require_scientific_storage(*paths)
        return
    require_readonly_assets(SCIENTIFIC_READ_ROOT, *paths)


def require_readonly_assets(root: Path, *paths: Path) -> None:
    """Verify contained assets on an explicitly configured read-only mount."""
    if not root.is_absolute() or not root.is_mount():
        raise OSError("PROTEINLAB_SCIENTIFIC_READ_ROOT must be an active absolute mount")
    root = root.resolve()
    device = root.stat().st_dev
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise OSError(f"Scientific asset escapes the read-only mount: {path}")
        existing = next(item for item in (resolved, *resolved.parents) if item.exists())
        if existing.stat().st_dev != device:
            raise OSError(f"Scientific asset is on another filesystem: {path}")


def require_scientific_storage(*paths: Path) -> None:
    root = SCIENTIFIC_MOUNT
    if STORAGE_OVERRIDE:
        if not root.is_absolute() or not root.is_dir():
            raise OSError("PROTEINLAB_SCIENTIFIC_ROOT must be an existing absolute directory")
        root = root.resolve()
        device = root.stat().st_dev
    else:
        if not WINDOWS_DRIVE.is_mount() or not root.is_mount():
            raise OSError("The ProteinLab scientific volume on E: is not mounted")
        device = root.stat().st_dev
        loop = Path(f"/sys/dev/block/{major(device)}:{minor(device)}/loop/backing_file")
        if not loop.is_file() or Path(loop.read_text().strip()) != BACKING_IMAGE:
            raise OSError("The mounted scientific volume does not use the ProteinLab E: image")
    filesystem = statvfs(root)
    if filesystem.f_flag & ST_RDONLY or not filesystem.f_bavail:
        raise OSError(f"Scientific storage needs a writable filesystem with free space: {root}")
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise OSError(f"Scientific path is outside the configured storage directory: {path}")
        existing = next(item for item in (resolved, *resolved.parents) if item.exists())
        if existing.stat().st_dev != device:
            raise OSError(f"Scientific path is on another filesystem: {path}")


def native_scratch() -> Path:
    path = SCIENTIFIC_MOUNT / ".local/native-scratch"
    require_scientific_storage(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path
