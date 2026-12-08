"""Restore configured Hybrid model and search data into a bounded RAM directory."""

import os
import subprocess
import sys
import tarfile
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlparse
from urllib.request import urlopen

from proteinlab.engine.casp.pair_geometry import TRROSETTA_MODEL_SHA256

MODEL_BYTES = 94_926_073
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_DATABASE_BYTES = 1024 * 1024 * 1024


def ram_path(value: str) -> Path:
    path = Path(value).resolve()
    if path == Path("/dev/shm") or not path.is_relative_to("/dev/shm"):
        raise ValueError("Hybrid runtime downloads require a path inside /dev/shm")
    return path


def download(urls: list[str], destination: Path, expected: str, max_bytes: int) -> None:
    if len(expected) != 64 or set(expected) - set("0123456789abcdef"):
        raise ValueError("Hybrid runtime download requires a pinned SHA-256")
    digest = sha256()
    total = 0
    deadline = monotonic() + 180
    with destination.open("xb") as output:
        for url in urls:
            if urlparse(url).scheme != "https":
                raise ValueError("Hybrid runtime assets require HTTPS")
            with urlopen(url, timeout=30) as response:
                while block := response.read(1024 * 1024):
                    if monotonic() > deadline:
                        raise TimeoutError("Hybrid runtime download exceeded its time budget")
                    total += len(block)
                    if total > max_bytes:
                        raise ValueError("Hybrid runtime download exceeds its size limit")
                    digest.update(block)
                    output.write(block)
    if digest.hexdigest() != expected:
        raise ValueError("Hybrid runtime download failed SHA-256 verification")


def stage_model(settings: dict) -> None:
    url = settings.get("PROTEINLAB_CASP_TRROSETTA_MODEL_URL")
    if not url:
        return
    root = ram_path(settings["PROTEINLAB_CASP_TRROSETTA_MODEL"])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    model = root / "saved_model.pb"
    if model.is_file():
        with model.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() == TRROSETTA_MODEL_SHA256:
                return
    with TemporaryDirectory(dir=root, prefix="download-") as scratch:
        candidate = Path(scratch) / "saved_model.pb"
        download([url], candidate, TRROSETTA_MODEL_SHA256, MODEL_BYTES)
        candidate.replace(model)


def publish_directory(candidate: Path, destination: Path, backup: Path) -> None:
    if destination.exists():
        destination.replace(backup)
    try:
        candidate.replace(destination)
    except OSError:
        if backup.exists():
            backup.replace(destination)
        raise


def extract_archive(archive: Path, destination: Path, max_bytes: int) -> None:
    destination.mkdir(mode=0o700)
    total = 0
    with tarfile.open(archive, "r:gz") as records:
        for member in records:
            total += member.size
            if total > max_bytes:
                raise ValueError("Hybrid archive exceeds its expanded size limit")
            records.extract(member, path=destination, filter="data")


def stage_blast_tools(settings: dict) -> None:
    url = settings.get("PROTEINLAB_CASP_BLAST_BUNDLE_URL")
    if not url:
        return
    expected = settings["PROTEINLAB_CASP_BLAST_BUNDLE_SHA256"]
    executable = ram_path(settings["PROTEINLAB_CASP_BLASTP"])
    root = executable.parent
    marker = root / ".bundle-sha256"
    if executable.is_file() and marker.is_file() and marker.read_text() == expected:
        return
    root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix="blast-") as scratch:
        work = Path(scratch)
        archive = work / "tools.tar.gz"
        download([url], archive, expected, 64 * 1024 * 1024)
        candidate = work / "tools"
        extract_archive(archive, candidate, 128 * 1024 * 1024)
        if not os.access(candidate / executable.name, os.X_OK):
            raise ValueError("Hybrid BLAST bundle is missing the configured executable")
        (candidate / ".bundle-sha256").write_text(expected)
        publish_directory(candidate, root, work / "previous")


def stage_database(settings: dict) -> None:
    urls = settings.get("PROTEINLAB_CASP_BLAST_ARCHIVE_URLS", "").split()
    if not urls:
        return
    expected = settings.get("PROTEINLAB_CASP_BLAST_ARCHIVE_SHA256", "")
    database = ram_path(settings["PROTEINLAB_CASP_BLAST_DATABASE"])
    root = database.parent
    marker = root / ".archive-sha256"
    if (
        database.with_suffix(".pin").is_file()
        and marker.is_file()
        and marker.read_text() == expected
    ):
        return
    root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix="database-") as scratch:
        work = Path(scratch)
        archive = work / "swissprot.tar.gz"
        download(urls, archive, expected, MAX_ARCHIVE_BYTES)
        extracted = work / "database"
        extract_archive(archive, extracted, MAX_DATABASE_BYTES)
        if not (extracted / database.with_suffix(".pin").name).is_file():
            raise ValueError("Hybrid BLAST archive does not contain the configured database")
        (extracted / ".archive-sha256").write_text(expected)
        publish_directory(extracted, root, work / "previous")


def stage_inference_packages(settings: dict) -> None:
    urls = settings.get("PROTEINLAB_CASP_INFERENCE_BUNDLE_URLS", "").split()
    if not urls and settings.get("PROTEINLAB_CASP_INSTALL_RUNTIME") != "1":
        return
    path = ram_path(settings["PROTEINLAB_CASP_TRROSETTA_PACKAGES"])
    requirement = Path(__file__).with_name("requirements-hybrid-runtime.txt")
    expected = (
        settings["PROTEINLAB_CASP_INFERENCE_BUNDLE_SHA256"]
        if urls
        else sha256(requirement.read_bytes()).hexdigest()
    )
    marker = path / ".requirements-sha256"
    if marker.is_file() and marker.read_text() == expected and (path / "tensorflow").is_dir():
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix="packages-") as scratch:
        work = Path(scratch)
        candidate = work / "dependencies"
        if urls:
            bundle = work / "packages.tar.gz"
            download(urls, bundle, expected, 1024 * 1024 * 1024)
            extract_archive(bundle, candidate, 2 * 1024 * 1024 * 1024)
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-cache-dir",
                    "--no-deps",
                    "--target",
                    str(candidate),
                    "-r",
                    str(requirement),
                ],
                env={**os.environ, "TMPDIR": scratch},
                check=True,
                timeout=180,
                stdout=subprocess.DEVNULL,
            )
        if not (candidate / "tensorflow").is_dir():
            raise ValueError("Hybrid inference bundle is missing TensorFlow")
        (candidate / ".requirements-sha256").write_text(expected)
        publish_directory(candidate, path, work / "previous")


def stage_optional_hybrid_runtime(settings: dict) -> None:
    for name, stage in (
        ("model", stage_model),
        ("BLAST+ tools", stage_blast_tools),
        ("sequence database", stage_database),
        ("inference dependencies", stage_inference_packages),
    ):
        try:
            stage(settings)
        except (
            OSError,
            ValueError,
            KeyError,
            tarfile.TarError,
            subprocess.SubprocessError,
        ) as error:
            print(f"Hybrid {name} restoration unavailable: {error}", file=sys.stderr)
