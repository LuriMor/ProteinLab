"""Enable exact-query scientific preparation for CASP Hybrid."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0023_enable_casp_guided_inputs"
down_revision = "0020_enable_casp_distance_rank"
branch_labels = None
depends_on = None

PIN_SHA256 = "ab65d2cd8e401d64ecb8dc9346e3eda06a2f8c2e415c2bbd7c69a7e34598b958"
PREVIOUS_ID = UUID("4fcf223f-2ddd-421a-ae30-698bd99a2294")
GUIDED_INPUTS_ID = UUID("aa3b0494-0212-467a-a64a-7b75bf3c17c0")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0023.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0023")
    pin = json.loads(content)
    op.drop_constraint("reference_sequence_length", "reference_predictions", type_="check")
    op.alter_column(
        "reference_predictions", "sequence", existing_type=sa.String(50), type_=sa.String(128)
    )
    op.create_check_constraint(
        "reference_sequence_length", "reference_predictions", "length(sequence) BETWEEN 1 AND 128"
    )
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions)
        .values(
            id=GUIDED_INPUTS_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
        .on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Preserve saved runs and longer AI references when rolling back the active catalogue.
    # Older application code still enforces the old reference limit before enqueueing.
    op.execute(versions.update().where(versions.c.id == GUIDED_INPUTS_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
