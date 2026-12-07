"""Register both ProteinLab-CASP configurations and freeze their manifests."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0013_enable_casp"
down_revision = "0012_enable_quark"
branch_labels = None
depends_on = None

PIN_SHA256 = "1391368f772fec36a6f56c5e5f3065faa09b511699c7c6ee06a654e1e695cd3c"
CONFIGURATIONS = (
    ("casp-classical", "ProteinLab-CASP Classical", UUID("fa7ac20b-517e-481f-a6ea-ed0fb2678658")),
    ("casp-hybrid", "ProteinLab-CASP Hybrid", UUID("689dcf26-d1d6-4555-a1a7-10a08b17ed07")),
)
algorithms = sa.table(
    "algorithms",
    sa.column("id", sa.String()),
    sa.column("name", sa.String()),
    sa.column("family", sa.String()),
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
    content = (Path(__file__).resolve().parents[1] / "data/casp-0013.json").read_bytes()
    if sha256(content).hexdigest() != PIN_SHA256:
        raise ValueError("The pinned ProteinLab-CASP catalogue did not match migration 0013")
    pin = json.loads(content)
    op.bulk_insert(
        algorithms,
        [
            {"id": algorithm_id, "name": name, "family": "remc"}
            for algorithm_id, name, _ in CONFIGURATIONS
        ],
    )
    for algorithm_id, _, version_id in CONFIGURATIONS:
        op.execute(
            versions.insert().values(
                id=version_id,
                algorithm_id=algorithm_id,
                version=pin[algorithm_id]["version"],
                specification=sa.cast(
                    sa.literal(json.dumps(pin[algorithm_id]["specification"])), JSONB()
                ),
                enabled=True,
            )
        )


def downgrade() -> None:
    algorithm_ids = [item[0] for item in CONFIGURATIONS]
    # Later CASP rollbacks retain disabled versions for history. Removing CASP
    # entirely still requires the run foreign key to allow removal of every version.
    op.execute(versions.delete().where(versions.c.algorithm_id.in_(algorithm_ids)))
    op.execute(algorithms.delete().where(algorithms.c.id.in_(algorithm_ids)))
