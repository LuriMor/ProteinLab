"""Register the independently implemented replica-exchange solver."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007_enable_remc"
down_revision = "0006_enable_ga"
branch_labels = None
depends_on = None

SNAPSHOT_SHA256 = "c49cd46d015e33a1ccdd60f245ea4bc374e9689fd473bb246b466865b33d4d78"

versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def solver() -> dict:
    content = (Path(__file__).resolve().parents[1] / "data" / "remc-0007.json").read_bytes()
    if sha256(content).hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("The pinned solver catalogue did not match migration 0007")
    return json.loads(content)


def upgrade() -> None:
    snapshot = solver()
    op.execute(
        versions.insert().values(
            id=UUID(snapshot["id"]),
            algorithm_id=snapshot["algorithm_id"],
            version=snapshot["version"],
            specification=sa.cast(sa.literal(json.dumps(snapshot["specification"])), JSONB()),
            enabled=True,
        )
    )


def downgrade() -> None:
    # Reject downgrade if a run references this immutable version.
    op.execute(versions.delete().where(versions.c.id == UUID(solver()["id"])))
