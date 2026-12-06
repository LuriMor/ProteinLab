"""Enable the versioned affine-prefix geometry backend for ProteinLab-CASP."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0014_enable_casp_parallel"
down_revision = "0013_enable_casp"
branch_labels = None
depends_on = None

PIN_SHA256 = "37af19e1f7bab400ff84bb96eb8a83b9fcd359343693e9cff828114afcf23beb"
PROFILES = (
    (
        "casp-classical",
        UUID("fa7ac20b-517e-481f-a6ea-ed0fb2678658"),
        UUID("1dda154e-cfad-454a-8784-027a94aa3220"),
    ),
    (
        "casp-hybrid",
        UUID("689dcf26-d1d6-4555-a1a7-10a08b17ed07"),
        UUID("bd631adb-badb-47de-b352-fc1427b2138d"),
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
    content = (Path(__file__).resolve().parents[1] / "data/casp-0014.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0014")
    profiles = json.loads(content)
    op.execute(
        versions.update()
        .where(versions.c.id.in_([item[1] for item in PROFILES]))
        .values(enabled=False)
    )
    for algorithm, _, version_id in PROFILES:
        pin = profiles[algorithm]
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
    op.execute(versions.delete().where(versions.c.id.in_([item[2] for item in PROFILES])))
    op.execute(
        versions.update()
        .where(versions.c.id.in_([item[1] for item in PROFILES]))
        .values(enabled=True)
    )
