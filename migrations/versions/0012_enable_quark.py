"""Pin the verified original QUARK QE solver profile."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0012_enable_quark"
down_revision = "0011_enable_rosetta_cm"
branch_labels = None
depends_on = None

VERSION_ID = UUID("01dfe376-59af-4e21-9c91-0d77b09bce98")
PIN_SHA256 = "8365f0e5c1b27d8c9ffc5ab5c8bd3e7b2beb9ee1ed492449eb99c3441ee06faa"
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/quark-0012.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned QUARK catalogue did not match migration 0012")
    pin = json.loads(content)
    op.execute(
        versions.insert().values(
            id=VERSION_ID,
            algorithm_id="quark",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
    )


def downgrade() -> None:
    op.execute(versions.delete().where(versions.c.id == VERSION_ID))
