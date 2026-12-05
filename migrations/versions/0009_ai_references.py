"""Cache exact-sequence external predictions and their source artifact metadata."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0009_ai_references"
down_revision = "0008_enable_hybrid"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "reference_predictions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("sequence", sa.String(50), nullable=False),
        sa.Column("sequence_sha256", sa.String(64), nullable=False),
        sa.Column("policy_version", sa.String(128), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column(
            "queued_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("retrieved_at", sa.DateTime(timezone=True)),
        sa.Column("failure_code", sa.String(64)),
        sa.Column("identity", sa.String(64)),
        sa.Column("provenance", JSONB(none_as_null=True)),
        sa.Column("structure", JSONB(none_as_null=True)),
        sa.UniqueConstraint("sequence", "policy_version", name="uq_reference_sequence_policy"),
        sa.CheckConstraint("length(sequence) BETWEEN 1 AND 50", name="reference_sequence_length"),
        sa.CheckConstraint(
            "status IN ('pending', 'ready', 'unavailable')", name="reference_status"
        ),
        sa.CheckConstraint(
            "(status = 'ready') = "
            "(identity IS NOT NULL AND provenance IS NOT NULL "
            "AND structure IS NOT NULL AND retrieved_at IS NOT NULL)",
            name="reference_ready_has_result",
        ),
        sa.CheckConstraint(
            "(status = 'unavailable') = (failure_code IS NOT NULL)",
            name="reference_unavailable_has_reason",
        ),
    )
    op.create_index(
        "ix_reference_queue",
        "reference_predictions",
        ["queued_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_table(
        "reference_artifacts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "reference_id", sa.Uuid(), sa.ForeignKey("reference_predictions.id"), nullable=False
        ),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("filename", sa.String(128), nullable=False),
        sa.Column("media_type", sa.String(128), nullable=False),
        sa.Column("source_url", sa.String(2048), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.UniqueConstraint("reference_id", "kind", name="uq_reference_artifact_kind"),
        sa.CheckConstraint("size_bytes BETWEEN 1 AND 1048576", name="reference_artifact_size"),
    )


def downgrade() -> None:
    op.drop_table("reference_artifacts")
    op.drop_table("reference_predictions")
