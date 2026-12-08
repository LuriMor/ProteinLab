"""Persistent one-worker queue and exact-sequence AI reference cache."""

from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    func,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.orm import Mapped, Session, mapped_column, relationship

from proteinlab.backend.artifacts import ArtifactStore
from proteinlab.backend.database import Base
from proteinlab.backend.reference_provider import REFERENCE_POLICY_VERSION, ExternalReference
from proteinlab.engine.contracts import ArtifactKind, ArtifactOutput, digest
from proteinlab.engine.reference_structure import MAX_REFERENCE_RESIDUES

MAX_ARTIFACT_BYTES = 1024 * 1024
MAX_ARTIFACTS = 6


class ReferencePrediction(Base):
    __tablename__ = "reference_predictions"
    __table_args__ = (
        UniqueConstraint("sequence", "policy_version", name="uq_reference_sequence_policy"),
        CheckConstraint(
            f"length(sequence) BETWEEN 1 AND {MAX_REFERENCE_RESIDUES}",
            name="reference_sequence_length",
        ),
        CheckConstraint("status IN ('pending', 'ready', 'unavailable')", name="reference_status"),
        CheckConstraint(
            "(status = 'ready') = "
            "(identity IS NOT NULL AND provenance IS NOT NULL "
            "AND structure IS NOT NULL AND retrieved_at IS NOT NULL)",
            name="reference_ready_has_result",
        ),
        CheckConstraint(
            "(status = 'unavailable') = (failure_code IS NOT NULL)",
            name="reference_unavailable_has_reason",
        ),
        Index(
            "ix_reference_queue",
            "queued_at",
            postgresql_where=text("status = 'pending'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    sequence: Mapped[str] = mapped_column(String(MAX_REFERENCE_RESIDUES))
    sequence_sha256: Mapped[str] = mapped_column(String(64))
    policy_version: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))
    queued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    retrieved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    failure_code: Mapped[str | None] = mapped_column(String(64))
    identity: Mapped[str | None] = mapped_column(String(64))
    provenance: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    structure: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    artifacts: Mapped[list["ReferenceArtifact"]] = relationship(
        order_by="ReferenceArtifact.kind", lazy="selectin"
    )


class ReferenceArtifact(Base):
    __tablename__ = "reference_artifacts"
    __table_args__ = (
        UniqueConstraint("reference_id", "kind", name="uq_reference_artifact_kind"),
        CheckConstraint("size_bytes BETWEEN 1 AND 1048576", name="reference_artifact_size"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    reference_id: Mapped[UUID] = mapped_column(ForeignKey("reference_predictions.id"))
    kind: Mapped[str] = mapped_column(String(64))
    filename: Mapped[str] = mapped_column(String(128))
    media_type: Mapped[str] = mapped_column(String(128))
    source_url: Mapped[str] = mapped_column(String(2048))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int]

    @property
    def run_id(self) -> UUID:
        """The storage owner ID within the dedicated reference namespace."""
        return self.reference_id


def reference_artifacts(run_artifacts: ArtifactStore) -> ArtifactStore:
    return ArtifactStore(run_artifacts.root / "references")


def reference_for_sequence(session: Session, sequence: str) -> ReferencePrediction | None:
    return session.scalar(
        select(ReferencePrediction).where(
            ReferencePrediction.sequence == sequence,
            ReferencePrediction.policy_version == REFERENCE_POLICY_VERSION,
        )
    )


def enqueue_reference(session: Session, sequence: str, *, retry: bool = False) -> None:
    """Queue a sequence once. Repeated requests never replace a successful reference."""
    if not sequence or len(sequence) > MAX_REFERENCE_RESIDUES:
        return
    session.execute(
        insert(ReferencePrediction)
        .values(
            id=uuid4(),
            sequence=sequence,
            sequence_sha256=sha256(sequence.encode("ascii")).hexdigest(),
            policy_version=REFERENCE_POLICY_VERSION,
            status="pending",
        )
        .on_conflict_do_nothing(constraint="uq_reference_sequence_policy")
    )
    if retry:
        session.execute(
            update(ReferencePrediction)
            .where(
                ReferencePrediction.sequence == sequence,
                ReferencePrediction.policy_version == REFERENCE_POLICY_VERSION,
                ReferencePrediction.status == "unavailable",
            )
            .values(status="pending", failure_code=None, queued_at=func.now())
        )


def next_reference(session: Session) -> tuple[UUID, str] | None:
    """The managed worker's existing advisory lock ensures a single consumer."""
    pending = session.execute(
        select(ReferencePrediction.id, ReferencePrediction.sequence)
        .where(
            ReferencePrediction.status == "pending",
            ReferencePrediction.policy_version == REFERENCE_POLICY_VERSION,
        )
        .order_by(ReferencePrediction.queued_at, ReferencePrediction.id)
        .limit(1)
    ).first()
    return (pending.id, pending.sequence) if pending else None


def fail_reference(session: Session, reference_id: UUID, code: str) -> None:
    session.execute(
        update(ReferencePrediction)
        .where(ReferencePrediction.id == reference_id, ReferencePrediction.status == "pending")
        .values(status="unavailable", failure_code=code)
    )


def save_reference(
    session: Session,
    storage: ArtifactStore,
    reference_id: UUID,
    prediction: ExternalReference,
) -> None:
    stored = session.get(ReferencePrediction, reference_id, with_for_update=True)
    if stored is None or stored.status != "pending":
        return
    if prediction.sequence != stored.sequence or prediction.structure.sequence != stored.sequence:
        raise ValueError("The provider sequence does not match its exact queued reference")
    artifacts = prediction.artifacts
    kinds = {artifact.kind for artifact in artifacts}
    if (
        "structure" not in kinds
        or len(kinds) != len(artifacts)
        or len(artifacts) > MAX_ARTIFACTS
        or any(not 0 < len(artifact.content) <= MAX_ARTIFACT_BYTES for artifact in artifacts)
    ):
        raise ValueError("Reference artifact set is missing, duplicate or exceeds its bounds")

    # A prior worker may have been interrupted before the database committed publication.
    # Only the locked, pending record can have its uncommitted files discarded.
    storage.discard(stored.id)
    files = []
    for artifact in artifacts:
        format_ = artifact.filename.rsplit(".", 1)[-1].lower()
        if format_ not in ("pdb", "cif", "mmcif", "json"):
            raise ValueError("Unsupported reference artifact format")
        published = storage.publish(
            stored.id,
            ArtifactOutput(
                kind=ArtifactKind.STRUCTURE
                if artifact.kind == "structure"
                else ArtifactKind.REPORT,
                format=format_,
                schema_version="ai-reference-original-v1",
                content=artifact.content,
            ),
        )
        files.append(
            ReferenceArtifact(
                id=published.id,
                kind=artifact.kind,
                filename=artifact.filename,
                media_type=artifact.media_type,
                source_url=artifact.source_url,
                sha256=published.sha256,
                size_bytes=published.size_bytes,
            )
        )
    stored.provenance = {
        "provider": prediction.provider,
        "model": prediction.model,
        "model_id": prediction.model_id,
        "model_version": prediction.model_version,
        "record_version": prediction.record_version,
        "source_url": prediction.source_url,
        "request_id": prediction.request_id,
    }
    stored.identity = digest(
        {
            "sequence": stored.sequence,
            "policy_version": stored.policy_version,
            **{key: value for key, value in stored.provenance.items() if key != "request_id"},
            "artifacts": {artifact.kind: artifact.sha256 for artifact in files},
        }
    )
    stored.structure = asdict(prediction.structure)
    stored.retrieved_at = prediction.retrieved_at.astimezone(UTC)
    stored.artifacts = files
    stored.status = "ready"
    session.flush()


def verified_reference_bytes(storage: ArtifactStore, artifact: ReferenceArtifact) -> bytes:
    with storage.open_verified(artifact) as handle:
        return handle.read()
