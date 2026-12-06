"""Pin RosettaCM and the longer native Abinitio wall policy."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0011_enable_rosetta_cm"
down_revision = "0010_native_folding"
branch_labels = None
depends_on = None

LEGACY_ROSETTA_ID = UUID("6a011430-baed-4fea-a385-d1587d882301")
PROFILES = (
    (
        "rosetta-cm",
        UUID("97ebb7fc-198b-4a9d-a887-fc38c479e753"),
        "9803dfbf362066933fb1200e402056140e3014ce71a573a1cc49bf8ab8bfa762",
    ),
    (
        "rosetta",
        UUID("d80c8d61-0b55-4da2-b45f-1860e1dad10e"),
        "2a92f8a063ab23f999eca9f83e8ed850ebfcaa5fd0fe7f1658857accfc682fec",
    ),
)
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    op.execute(versions.update().where(versions.c.id == LEGACY_ROSETTA_ID).values(enabled=False))
    for algorithm, version_id, digest in PROFILES:
        content = (Path(__file__).resolve().parents[1] / f"data/{algorithm}-0011.json").read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"The pinned {algorithm} catalogue did not match migration 0011")
        pin = json.loads(content)
        op.execute(
            versions.insert().values(
                id=version_id,
                algorithm_id=algorithm,
                version=pin["version"],
                specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
                enabled=True,
            )
        )


def downgrade() -> None:
    op.execute(versions.delete().where(versions.c.id.in_([item[1] for item in PROFILES])))
    op.execute(versions.update().where(versions.c.id == LEGACY_ROSETTA_ID).values(enabled=True))
