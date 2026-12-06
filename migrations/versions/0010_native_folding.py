"""Register the classical folding catalogue and pin the Rosetta solver version."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0010_native_folding"
down_revision = "0009_ai_references"
branch_labels = None
depends_on = None

ROSETTA_ID = UUID("6a011430-baed-4fea-a385-d1587d882301")
ROSETTA_PIN_SHA256 = "e462cc4159bb13ccde805d870b0c74da7953e9fefba2499c357d4ba52f239283"
NATIVE_ALGORITHMS = (
    {"id": "rosetta", "name": "Rosetta (Monte Carlo)", "family": "sa"},
    {"id": "quark", "name": "QUARK (Replica Exchange Monte Carlo)", "family": "remc"},
    {"id": "rosetta-cm", "name": "RosettaCM (Template-Based)", "family": "threading"},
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
    op.drop_constraint("algorithm_family", "algorithms", type_="check")
    op.alter_column("algorithms", "family", existing_type=sa.String(6), type_=sa.String(9))
    op.create_check_constraint(
        "algorithm_family", "algorithms", "family IN ('sa', 'ga', 'remc', 'hybrid', 'threading')"
    )
    op.bulk_insert(algorithms, list(NATIVE_ALGORITHMS))
    content = (Path(__file__).resolve().parents[1] / "data/rosetta-0010.json").read_bytes()
    if sha256(content).hexdigest() != ROSETTA_PIN_SHA256:
        raise ValueError("The pinned Rosetta catalogue did not match migration 0010")
    pin = json.loads(content)
    op.execute(
        versions.insert().values(
            id=ROSETTA_ID,
            algorithm_id="rosetta",
            version=pin["version"],
            specification=sa.cast(sa.literal(json.dumps(pin["specification"])), JSONB()),
            enabled=True,
        )
    )


def downgrade() -> None:
    op.execute(versions.delete().where(versions.c.id == ROSETTA_ID))
    op.execute(
        algorithms.delete().where(algorithms.c.id.in_([row["id"] for row in NATIVE_ALGORITHMS]))
    )
    op.drop_constraint("algorithm_family", "algorithms", type_="check")
    op.alter_column("algorithms", "family", existing_type=sa.String(9), type_=sa.String(6))
    op.create_check_constraint(
        "algorithm_family", "algorithms", "family IN ('sa', 'ga', 'remc', 'hybrid')"
    )
