import os
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from uuid import UUID, uuid4

from proteinlab.backend.models import Artifact
from proteinlab.engine.contracts import ArtifactOutput


class ArtifactUnavailable(Exception):
    """The artifact could not be read with its recorded content identity."""


class ArtifactStore:
    """Only paths derived from known run and artifact UUIDs may be read or written."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def directory(self, run_id: UUID) -> Path:
        path = self.root / run_id.hex
        if path.is_symlink() or path.resolve() != path:
            raise ArtifactUnavailable("Artifact directory is unavailable")
        return path

    def publish(self, run_id: UUID, value: ArtifactOutput) -> Artifact:
        artifact_id = uuid4()
        folder = self.directory(run_id)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=folder, prefix="staged-", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(value.content)
                handle.flush()
                os.fsync(handle.fileno())
                temporary.replace(folder / artifact_id.hex)
            finally:
                temporary.unlink(missing_ok=True)
        # Persist the directory entries before the database can report a result.
        for directory in (folder, self.root):
            with self.open_directory(directory) as descriptor:
                os.fsync(descriptor)
        return Artifact(
            id=artifact_id,
            run_id=run_id,
            kind=value.kind,
            format=value.format,
            schema_version=value.schema_version,
            sha256=sha256(value.content).hexdigest(),
            size_bytes=len(value.content),
        )

    @staticmethod
    @contextmanager
    def open_directory(path: Path) -> Iterator[int]:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            yield descriptor
        finally:
            os.close(descriptor)

    def open_verified(self, artifact: Artifact) -> BinaryIO:
        try:
            with self.open_directory(self.directory(artifact.run_id)) as descriptor:
                fd = os.open(
                    artifact.id.hex, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor
                )
            handle = os.fdopen(fd, "rb")
            try:
                if (
                    os.fstat(handle.fileno()).st_size != artifact.size_bytes
                    or file_digest(handle, "sha256").hexdigest() != artifact.sha256
                ):
                    raise ArtifactUnavailable("Artifact content failed its integrity check")
                handle.seek(0)
                return handle
            except BaseException:
                handle.close()
                raise
        except OSError:
            raise ArtifactUnavailable("Artifact is unavailable") from None

    def verify(self, artifact: Artifact) -> bool:
        try:
            with self.open_verified(artifact):
                return True
        except ArtifactUnavailable:
            return False

    def discard(self, run_id: UUID) -> None:
        """Discard files from a known unsuccessful run with no committed result."""
        try:
            folder = self.directory(run_id)
        except ArtifactUnavailable:
            return
        if not folder.exists():
            return
        with self.open_directory(folder) as descriptor:
            for name in os.listdir(descriptor):
                os.unlink(name, dir_fd=descriptor)
        folder.rmdir()
