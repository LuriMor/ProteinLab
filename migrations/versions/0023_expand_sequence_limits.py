"""Expand AI references to the ESMFold v1 service limit."""

import sqlalchemy as sa
from alembic import op

revision = "0023_expand_sequence_limits"
down_revision = "0022_example_names"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("reference_sequence_length", "reference_predictions", type_="check")
    op.alter_column(
        "reference_predictions",
        "sequence",
        existing_type=sa.String(50),
        type_=sa.String(400),
        existing_nullable=False,
    )
    op.create_check_constraint(
        "reference_sequence_length",
        "reference_predictions",
        "length(sequence) BETWEEN 1 AND 400",
    )


def downgrade() -> None:
    op.execute(
        """DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM reference_predictions WHERE length(sequence) > 50) THEN
            RAISE EXCEPTION 'Cannot restore the 50-residue reference limit while longer records exist';
        END IF;
        END $$"""
    )
    op.drop_constraint("reference_sequence_length", "reference_predictions", type_="check")
    op.alter_column(
        "reference_predictions",
        "sequence",
        existing_type=sa.String(400),
        type_=sa.String(50),
        existing_nullable=False,
    )
    op.create_check_constraint(
        "reference_sequence_length",
        "reference_predictions",
        "length(sequence) BETWEEN 1 AND 50",
    )
