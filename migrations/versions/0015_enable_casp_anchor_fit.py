"""Enable optional target-coordinate fitting for the CASP Hybrid solver."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0015_enable_casp_anchor_fit"
down_revision = "0014_enable_casp_parallel"
branch_labels = None
depends_on = None

PIN_SHA256 = "66a9be68df75908d2836d5552ff99b66e5bb821e2e371657371adf7c1d42ebff"
PREVIOUS_ID = UUID("bd631adb-badb-47de-b352-fc1427b2138d")
ANCHORED_ID = UUID("fc526f72-e5c0-4af0-b7d4-9804472cf974")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0015.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0015")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        versions.insert().values(
            id=ANCHORED_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
    )


def downgrade() -> None:
    op.execute(versions.delete().where(versions.c.id == ANCHORED_ID))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
