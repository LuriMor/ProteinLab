"""Enable geometry-seeded assembly for CASP Hybrid."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0018_enable_casp_pair_embedding"
down_revision = "0017_enable_casp_pair_geometry"
branch_labels = None
depends_on = None

PIN_SHA256 = "c0188ea1d8775f58eb4a191844a9dec28a6ec1f42a89293426983bc4cbd58975"
PREVIOUS_ID = UUID("a67915fd-9389-4e22-8459-8e248f06fe92")
EMBEDDING_ID = UUID("02752970-a5f2-4128-93ad-a6dd766ed8c6")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0018.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0018")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions)
        .values(
            id=EMBEDDING_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
        .on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Saved runs still reference this catalogue version after rollback.
    op.execute(versions.update().where(versions.c.id == EMBEDDING_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
