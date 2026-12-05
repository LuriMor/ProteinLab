#!/usr/bin/env python3
"""Remove unchanged test-owned drafts from the checkout's local database."""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel
from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from proteinlab.backend.config import Settings
from proteinlab.backend.models import Entry, EntrySource, Run


class DraftRecord(BaseModel):
    id: UUID
    source: Literal["user"]
    title: str
    original_sequence: str
    sequence: str
    created_at: AwareDatetime
    updated_at: AwareDatetime


class CleanupManifest(BaseModel):
    started_at: AwareDatetime
    origin: Literal["http://127.0.0.1:5174"]
    drafts: list[DraftRecord]


def remove_draft(session: Session, expected: DraftRecord, started_at: datetime) -> str:
    if expected.id.version != 4 or expected.created_at < started_at:
        return "outside_test_lifetime"
    entry = session.scalar(select(Entry).where(Entry.id == expected.id).with_for_update())
    if entry is None:
        return "already_absent"
    if entry.source != EntrySource.USER:
        return "source_changed"
    if any(
        getattr(entry, field) != getattr(expected, field)
        for field in ("title", "original_sequence", "sequence", "created_at", "updated_at")
    ):
        return "entry_changed"
    if session.scalar(select(Run.id).where(Run.entry_id == expected.id).limit(1)) is not None:
        return "has_runs"
    session.delete(entry)
    return "removed"


def main() -> None:
    manifest = CleanupManifest.model_validate_json(Path(sys.argv[1]).read_text())
    database = make_url(Settings().database_url.get_secret_value())
    if (database.host, database.port, database.database) != ("127.0.0.1", 55432, "proteinlab"):
        raise SystemExit("Cleanup requires the managed local ProteinLab database.")
    engine = create_engine(database, hide_parameters=True)
    try:
        with Session(engine) as session, session.begin():
            results = [
                {"id": str(draft.id), "status": remove_draft(session, draft, manifest.started_at)}
                for draft in sorted(manifest.drafts, key=lambda record: record.id)
            ]
        print(json.dumps(results))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
