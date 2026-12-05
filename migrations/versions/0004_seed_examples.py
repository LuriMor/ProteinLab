"""Seed immutable examples from a pinned wwPDB sequence-only snapshot."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004_seed_examples"
down_revision = "0003_algorithm_identity"
branch_labels = None
depends_on = None

SNAPSHOT_SHA256 = "f62aa5d7e4b55613501c3fc588b5dc6f0ba2551d1b72e765add9c8d30806e269"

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
    content = (Path(__file__).resolve().parents[1] / "data" / "examples-0004.json").read_bytes()
    if sha256(content).hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("The pinned example catalogue did not match migration 0004")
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
    op.execute(
        """
        CREATE FUNCTION enforce_read_only_example() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
          RAISE EXCEPTION 'Example entries are read-only' USING ERRCODE = '23514';
        END;
        $$;
        """
    )
    op.execute(
        "CREATE TRIGGER example_entries_read_only BEFORE UPDATE OR DELETE ON entries "
        "FOR EACH ROW WHEN (OLD.source = 'example') EXECUTE FUNCTION enforce_read_only_example()"
    )


def downgrade() -> None:
    ids = [UUID(example["id"]) for example in examples()]
    op.execute("DROP TRIGGER example_entries_read_only ON entries")
    op.execute("DROP FUNCTION enforce_read_only_example()")
    # Existing foreign keys protect runs referencing an example during downgrade.
    op.execute(entries.delete().where(entries.c.id.in_(ids), entries.c.source == "example"))
