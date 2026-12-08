"""Require requested Hybrid guidance instead of implicit Classical fallback."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0025_require_hybrid_guidance"
down_revision = "0024_enable_casp_guided_inputs"
branch_labels = None
depends_on = None

PIN_SHA256 = "8dc2a46263ea34440d6c389b48f0fe9043f9b3a0f6facde130eb1c8d1e11e49e"
PREVIOUS_ID = UUID("aa3b0494-0212-467a-a64a-7b75bf3c17c0")
GUIDED_INPUTS_ID = UUID("d40e0fb9-91dd-4d05-b6ad-5042f04e40c5")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0025.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0025")
    pin = json.loads(content)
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
