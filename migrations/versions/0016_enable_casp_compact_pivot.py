"""Enable compacting local proposals for CASP Classical."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0016_enable_casp_compact_pivot"
down_revision = "0015_enable_casp_anchor_fit"
branch_labels = None
depends_on = None

PIN_SHA256 = "a9911d1e3ff3778148fe63a9a65a75a935abb04cc4f3410d564861359c5d626b"
PREVIOUS_ID = UUID("1dda154e-cfad-454a-8784-027a94aa3220")
COMPACT_ID = UUID("910e413d-4de2-42f0-9875-e0f6faaf9a9b")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-classical-0016.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0016")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions).values(
            id=COMPACT_ID,
            algorithm_id="casp-classical",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        ).on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Saved runs still reference this catalogue version after rollback.
    op.execute(versions.update().where(versions.c.id == COMPACT_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
