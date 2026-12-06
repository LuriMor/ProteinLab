"""Register the opt-in Rosetta profile with independent native trajectories."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0016_enable_rosetta_multicore"
down_revision = "0015_enable_casp_anchor_fit"
branch_labels = None
depends_on = None

PIN_SHA256 = "ac8e601a08e64a64b016f0d785507c78173529fb46f49c46620882b05c4f17a8"
MULTICORE_ID = UUID("de1f8d79-c66d-4390-b54e-d482fea33af8")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/rosetta-0016.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned Rosetta catalogue did not match migration 0016")
    pin = json.loads(content)
    op.execute(
        versions.insert().values(
            id=MULTICORE_ID,
            algorithm_id="rosetta",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=False,
        )
    )


def downgrade() -> None:
    op.execute(versions.delete().where(versions.c.id == MULTICORE_ID))
