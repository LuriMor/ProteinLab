"""Enable optional peptide bridge and clearance repair for CASP Hybrid."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0019_enable_casp_bridge_repair"
down_revision = "0018_enable_casp_pair_embedding"
branch_labels = None
depends_on = None

PIN_SHA256 = "cb303217ef5146d220eb0ee60b7f315fb0927286b44d51a461d593766b67f1dc"
PREVIOUS_ID = UUID("02752970-a5f2-4128-93ad-a6dd766ed8c6")
BRIDGE_ID = UUID("6e481706-a84d-4374-bfdb-06a5218e2d78")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0019.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0019")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions)
        .values(
            id=BRIDGE_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
        .on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Saved runs still reference this catalogue version after rollback.
    op.execute(versions.update().where(versions.c.id == BRIDGE_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
