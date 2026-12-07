"""Enable optional broad-distance archive selection for CASP Hybrid."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0020_enable_casp_distance_rank"
down_revision = "0019_enable_casp_bridge_repair"
branch_labels = None
depends_on = None

PIN_SHA256 = "f812c305c1d988777a243ba3e59b2fba97ebc8bfde793754fa75ac7f97c49dbf"
PREVIOUS_ID = UUID("6e481706-a84d-4374-bfdb-06a5218e2d78")
DISTANCE_RANK_ID = UUID("4fcf223f-2ddd-421a-ae30-698bd99a2294")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0020.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0020")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions)
        .values(
            id=DISTANCE_RANK_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
        .on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Saved runs still reference this catalogue version after rollback.
    op.execute(versions.update().where(versions.c.id == DISTANCE_RANK_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
