from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from proteinlab.backend.database import Base
from proteinlab.engine.contracts import ArtifactKind, Representation


class EntrySource(StrEnum):
    USER = "user"
    EXAMPLE = "example"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AlgorithmFamily(StrEnum):
    SA = "sa"
    GA = "ga"
    REMC = "remc"
    HYBRID = "hybrid"
    THREADING = "threading"


def domain_values(enum: type[StrEnum], name: str) -> Enum:
    return Enum(
        enum,
        name=name,
        native_enum=False,
        create_constraint=True,
        validate_strings=True,
        values_callable=lambda members: [member.value for member in members],
    )


class Entry(Base):
    __tablename__ = "entries"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    source: Mapped[EntrySource] = mapped_column(domain_values(EntrySource, "entry_source"))
    title: Mapped[str] = mapped_column(String(200))
    original_sequence: Mapped[str] = mapped_column(Text)
    sequence: Mapped[str] = mapped_column(Text)
    sequence_hash: Mapped[str] = mapped_column(String(64))
    sequence_length: Mapped[int]
    provenance: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Algorithm(Base):
    __tablename__ = "algorithms"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    family: Mapped[AlgorithmFamily] = mapped_column(
        domain_values(AlgorithmFamily, "algorithm_family")
    )
    versions: Mapped[list["AlgorithmVersion"]] = relationship(
        back_populates="algorithm", order_by="AlgorithmVersion.version", lazy="selectin"
    )


class AlgorithmVersion(Base):
    __tablename__ = "algorithm_versions"
    __table_args__ = (
        Index(
            "uq_algorithm_enabled_version",
            "algorithm_id",
            unique=True,
            postgresql_where=text("enabled"),
        ),
        UniqueConstraint("algorithm_id", "version", name="uq_algorithm_version"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    algorithm_id: Mapped[str] = mapped_column(ForeignKey("algorithms.id"))
    version: Mapped[str] = mapped_column(String(128))
    specification: Mapped[dict] = mapped_column(JSONB)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    algorithm: Mapped[Algorithm] = relationship(back_populates="versions")


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        Index("ix_runs_entry_configuration", "entry_id", "configuration_key"),
        Index("ix_runs_entry_history", "entry_id", "created_at"),
        Index(
            "uq_runs_active_fingerprint",
            "entry_id",
            "fingerprint",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
        Index(
            "ix_runs_queue",
            "created_at",
            postgresql_where=text("status = 'queued'"),
        ),
        CheckConstraint(
            "(status = 'running') = (worker_token IS NOT NULL)", name="run_worker_ownership"
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    entry_id: Mapped[UUID] = mapped_column(ForeignKey("entries.id"))
    algorithm_version_id: Mapped[UUID] = mapped_column(ForeignKey("algorithm_versions.id"))
    snapshot: Mapped[dict] = mapped_column(JSONB)
    requested: Mapped[dict] = mapped_column(JSONB)
    fingerprint: Mapped[str] = mapped_column(String(64))
    configuration_key: Mapped[str] = mapped_column(String(64))
    implicit_seed: Mapped[bool]
    status: Mapped[RunStatus] = mapped_column(domain_values(RunStatus, "run_status"))
    worker_token: Mapped[UUID | None]
    cancel_requested: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    progress: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    failure_code: Mapped[str | None] = mapped_column(String(64))
    evaluations: Mapped[int | None] = mapped_column(BigInteger)
    elapsed_ms: Mapped[int | None] = mapped_column(BigInteger)
    termination: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    result: Mapped["RunResult | None"] = relationship(lazy="selectin")


class RunResult(Base):
    __tablename__ = "run_results"

    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    representation: Mapped[Representation] = mapped_column(
        domain_values(Representation, "result_representation")
    )
    objective: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    metrics: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    artifacts: Mapped[list["Artifact"]] = relationship(lazy="selectin", order_by="Artifact.id")


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        CheckConstraint("size_bytes > 0", name="artifact_nonempty"),
        Index("ix_artifacts_run_id", "run_id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("run_results.run_id"))
    kind: Mapped[ArtifactKind] = mapped_column(domain_values(ArtifactKind, "artifact_kind"))
    format: Mapped[str] = mapped_column(String(64))
    schema_version: Mapped[str] = mapped_column(String(128))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
