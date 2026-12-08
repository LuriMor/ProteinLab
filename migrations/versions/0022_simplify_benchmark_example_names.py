"""Use protein names as the benchmark example titles."""

from uuid import UUID

import sqlalchemy as sa
from alembic import op

revision = "0022_example_names"
down_revision = "0021_seed_benchmark_examples"
branch_labels = None
depends_on = None

entries = sa.table(
    "entries",
    sa.column("id", sa.Uuid()),
    sa.column("source", sa.String()),
    sa.column("title", sa.String()),
)
TITLES = {
    UUID("fdc372ad-b894-53ff-b3f8-d5e83786ac28"): "SUMO1",
    UUID("54aa9aa2-879d-54a5-afbb-9418b85f8673"): "Acylphosphatase",
    UUID("b8a9da64-79c8-5fd3-bc07-6b30043e2a09"): "Ubiquitin",
}
OLD_TITLES = {
    UUID("fdc372ad-b894-53ff-b3f8-d5e83786ac28"): "SUMO1 (benchmark target)",
    UUID("54aa9aa2-879d-54a5-afbb-9418b85f8673"): "Acylphosphatase (benchmark target)",
    UUID("b8a9da64-79c8-5fd3-bc07-6b30043e2a09"): "Ubiquitin (benchmark control)",
}


def set_titles(titles: dict[UUID, str]) -> None:
    op.execute("ALTER TABLE entries DISABLE TRIGGER example_entries_read_only")
    for entry_id, title in titles.items():
        op.execute(
            entries.update()
            .where(entries.c.id == entry_id, entries.c.source == "example")
            .values(title=title)
        )
    op.execute("ALTER TABLE entries ENABLE TRIGGER example_entries_read_only")


def upgrade() -> None:
    set_titles(TITLES)


def downgrade() -> None:
    set_titles(OLD_TITLES)
