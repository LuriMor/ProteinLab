"""Register the first independently implemented molecular solver version."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005_enable_sa"
down_revision = "0004_seed_examples"
branch_labels = None
depends_on = None

SNAPSHOT_SHA256 = "407f5ca47f86a24a42c2ef89a035a28f53433a06323f16828b78b09b36e5357a"

versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def solver() -> dict:
    content = (Path(__file__).resolve().parents[1] / "data" / "sa-0005.json").read_bytes()
    if sha256(content).hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("The pinned solver catalogue did not match migration 0005")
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
