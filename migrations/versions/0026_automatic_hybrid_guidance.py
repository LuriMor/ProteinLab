"""Enable automatic Hybrid input preparation and recorded recovery."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, insert

revision = "0026_automatic_hybrid_guidance"
down_revision = "0025_require_hybrid_guidance"
branch_labels = None
depends_on = None

PIN_SHA256 = "d2bad3eb1d8e997bf2b73693959f68482884d1c7bab0ff74cd6526045bc0c86e"
PREVIOUS_ID = UUID("d40e0fb9-91dd-4d05-b6ad-5042f04e40c5")
GUIDED_INPUTS_ID = UUID("8750bf82-3d2a-4091-a564-3c290d9d5f55")
versions = sa.table(
    "algorithm_versions",
    sa.column("id", sa.Uuid()),
    sa.column("algorithm_id", sa.String()),
    sa.column("version", sa.String()),
    sa.column("specification", JSONB()),
    sa.column("enabled", sa.Boolean()),
)


def upgrade() -> None:
    content = (Path(__file__).resolve().parents[1] / "data/casp-hybrid-0026.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0026")
    pin = json.loads(content)
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=False))
    op.execute(
        insert(versions)
        .values(
            id=GUIDED_INPUTS_ID,
            algorithm_id="casp-hybrid",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
        .on_conflict_do_update(index_elements=[versions.c.id], set_={"enabled": True})
    )


def downgrade() -> None:
    # Preserve saved runs and longer AI references when rolling back the active catalogue.
    # Older application code still enforces the old reference limit before enqueueing.
    op.execute(versions.update().where(versions.c.id == GUIDED_INPUTS_ID).values(enabled=False))
    op.execute(versions.update().where(versions.c.id == PREVIOUS_ID).values(enabled=True))
