"""Enable optional learned pair geometry for CASP Hybrid."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0017_enable_casp_pair_geometry"
down_revision = "0016_enable_casp_compact_pivot"
branch_labels = None
depends_on = None

PIN_SHA256 = "08b2b86c8950d2fcb657efbed64709e30b10e6ccd8af9128b7a40eae74612d83"
PREVIOUS_ID = UUID("fc526f72-e5c0-4af0-b7d4-9804472cf974")
GEOMETRY_ID = UUID("a67915fd-9389-4e22-8459-8e248f06fe92")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0017.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0017")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions)
        .values(
            id=GEOMETRY_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
        .on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Saved runs still reference this catalogue version after rollback.
    op.execute(versions.update().where(versions.c.id == GEOMETRY_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
