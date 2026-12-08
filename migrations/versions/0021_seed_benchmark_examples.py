"""Add benchmark-linked sequences to the immutable example library."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0021_seed_benchmark_examples"
down_revision = "0020_enable_casp_distance_rank"
branch_labels = None
depends_on = None

SNAPSHOT_SHA256 = "81149a08b01f1de45f06233541e4805be2c2856b195d2d94e54bd39f456d9dd8"
EXAMPLE_IDS = (
    UUID("fdc372ad-b894-53ff-b3f8-d5e83786ac28"),
    UUID("54aa9aa2-879d-54a5-afbb-9418b85f8673"),
    UUID("b8a9da64-79c8-5fd3-bc07-6b30043e2a09"),
)
entries = sa.table(
    "entries",
    sa.column("id", sa.Uuid()),
    sa.column("source", sa.String()),
    sa.column("title", sa.String()),
    sa.column("original_sequence", sa.Text()),
    sa.column("sequence", sa.Text()),
    sa.column("sequence_hash", sa.String()),
    sa.column("sequence_length", sa.Integer()),
    sa.column("provenance", JSONB()),
)


def examples() -> list[dict]:
    content = (Path(__file__).resolve().parents[1] / "data" / "examples-0021.json").read_bytes()
    if sha256(content).hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("The pinned benchmark example catalogue did not match migration 0021")
    return json.loads(content)["examples"]


def upgrade() -> None:
    for example in examples():
        sequence = example["sequence"]
        op.execute(
            entries.insert().values(
                id=UUID(example["id"]),
                source="example",
                title=example["title"],
                original_sequence=sequence,
                sequence=sequence,
                sequence_hash=example["provenance"]["sequence_sha256"],
                sequence_length=len(sequence),
                provenance=sa.cast(sa.literal(json.dumps(example["provenance"])), JSONB()),
            )
        )


def downgrade() -> None:
    # The examples trigger forbids user-facing edits; migration rollback may remove its own rows.
    op.execute("ALTER TABLE entries DISABLE TRIGGER example_entries_read_only")
    op.execute(entries.delete().where(entries.c.id.in_(EXAMPLE_IDS), entries.c.source == "example"))
    op.execute("ALTER TABLE entries ENABLE TRIGGER example_entries_read_only")
