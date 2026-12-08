"""Retrieve query-anchored alignments from configured sequence databases."""

import json
import math
import os
import subprocess
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from time import monotonic

from proteinlab.engine.casp.colabfold_msa import remote_alignment
from proteinlab.engine.casp.pair_inference import ALPHABET, MAX_ROWS
from proteinlab.engine.contracts import ExecutionContext

MAX_E_VALUE = 0.001
MIN_QUERY_COVERAGE = 0.65
_MAX_REPORT_BYTES = 1024 * 1024
_MIN_DIVERSE_ROWS = 8
_MIN_REMOTE_DIVERSITY = 4


def search_release() -> str | None:
    primary = os.getenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE")
    fallback = os.getenv("PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE")
    remote = os.getenv("PROTEINLAB_CASP_COLABFOLD_URL")
    if not fallback and not remote:
        return primary
    identity = (
        primary, fallback, remote, os.getenv("PROTEINLAB_CASP_COLABFOLD_RELEASE"),
    )
    return "cascade-v1-" + sha256(json.dumps(identity).encode()).hexdigest()


def search_receipt_current(search: dict) -> bool:
    release = search.get("search_release", search.get("database_release"))
    return not search.get("search_incomplete") and (release is None or release == search_release())


def _diverse_rows(alignment: bytes) -> int:
    """Count up to eight representatives under the existing 80% identity convention."""
    representatives: list[bytes] = []
    for row in alignment.splitlines():
        if row.startswith(b">"):
            continue
        for existing in representatives:
            comparable = identical = 0
            for a, b in zip(row, existing, strict=True):
                if a != 45 and b != 45:
                    comparable += 1
                    identical += a == b
            if comparable >= 0.65 * len(row) and identical >= 0.8 * comparable:
                break
        else:
            representatives.append(row)
            if len(representatives) == _MIN_DIVERSE_ROWS:
                break
    return len(representatives)


def project_hits(sequence: str, report: str) -> bytes | None:
    """Keep one statistically eligible HSP per subject, projected onto query columns."""
    hits = []
    for line in report.splitlines():
        subject, start, query, aligned, score = line.split("\t")
        e_value = float(score)
        if not math.isfinite(e_value) or not 0 <= e_value <= MAX_E_VALUE:
            continue
        start = int(start) - 1
        ungapped = query.replace("-", "")
        if (
            start < 0
            or len(query) != len(aligned)
            or sequence[start : start + len(ungapped)] != ungapped
            or len(ungapped) < MIN_QUERY_COVERAGE * len(sequence)
        ):
            continue
        projection = "".join(
            s if s in ALPHABET else "-" for q, s in zip(query, aligned, strict=True) if q != "-"
        )
        row = "-" * start + projection + "-" * (len(sequence) - start - len(projection))
        # Match the existing trRosetta alignment-conditioning gate.
        if row.count("-") <= 0.3 * len(sequence):
            hits.append((e_value, subject, row))
    rows = [sequence]
    seen_subjects = set()
    seen_rows = {sequence}
    for _, subject, row in sorted(hits):
        if subject in seen_subjects:
            continue
        seen_subjects.add(subject)
        if row not in seen_rows:
            rows.append(row)
            seen_rows.add(row)
        if len(rows) == MAX_ROWS:
            break
    if len(rows) == 1:
        return None
    return "".join(f">row{index}\n{row}\n" for index, row in enumerate(rows)).encode("ascii")


def wait_for_preparation(
    process: subprocess.Popen, context: ExecutionContext, allowance: float
) -> bool:
    """Poll within the preparation allowance while preserving run cancellation."""
    deadline = monotonic() + allowance
    while process.poll() is None:
        context.checkpoint()
        remaining = deadline - monotonic()
        if remaining <= 0:
            process.kill()
            return False
        try:
            process.wait(timeout=min(remaining, 0.25))
        except subprocess.TimeoutExpired:
            continue
    context.checkpoint()
    return True


def search_alignment(
    sequence: str, work: Path, context: ExecutionContext, fallback: bool = False,
    deadline: float | None = None,
) -> tuple[bytes | None, dict]:
    database = os.getenv(
        "PROTEINLAB_CASP_BLAST_FALLBACK_DATABASE" if fallback else "PROTEINLAB_CASP_BLAST_DATABASE"
    )
    release = os.getenv(
        "PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE" if fallback else "PROTEINLAB_CASP_BLAST_DATABASE_RELEASE"
    )
    if not database or not release:
        return None, {"status": "search-unconfigured"}
    if not Path(database).is_absolute():
        raise ValueError("The BLAST database prefix must be absolute")
    executable = os.getenv("PROTEINLAB_CASP_BLASTP", "blastp")
    task = "blastp-short" if len(sequence) < 30 else "blastp"
    metadata = {"method": task, "database_release": release, "network_requests": 0}
    limit = context.remaining_seconds()
    allowance = 20.0 if limit is None else min(20.0, limit / 5)
    if deadline is not None:
        allowance = min(12.0 if fallback else 8.0, deadline - monotonic())
    if allowance < 1:
        return None, {**metadata, "status": "search-budget-unavailable"}
    query = work / "search.fasta"
    report = work / "search.tsv"
    query.write_text(f">query\n{sequence}\n", encoding="ascii")
    with (
        (work / "search.log").open("wb") as errors,
        subprocess.Popen(
            [
                executable,
                "-task",
                task,
                "-db",
                database,
                "-query",
                str(query),
                "-num_threads",
                "1",
                "-evalue",
                str(MAX_E_VALUE),
                "-max_target_seqs",
                str(MAX_ROWS),
                "-max_hsps",
                "1",
                "-outfmt",
                "6 sseqid qstart qseq sseq evalue",
                "-out",
                str(report),
            ],
            stdout=subprocess.DEVNULL,
            stderr=errors,
        ) as process,
    ):
        try:
            if not wait_for_preparation(process, context, allowance):
                return None, {**metadata, "status": "search-timeout"}
            if process.returncode:
                error = (work / "search.log").read_text(errors="replace")[:2048].strip()
                raise OSError(f"BLAST+ exited with status {process.returncode}: {error}")
        finally:
            if process.poll() is None:
                process.kill()
    with report.open("rb") as stream:
        raw = stream.read(_MAX_REPORT_BYTES + 1)
    if len(raw) > _MAX_REPORT_BYTES:
        raise ValueError("BLAST report exceeds its configured size limit")
    return raw, metadata


def retrieve_alignment(
    sequence: str,
    work: Path,
    context: ExecutionContext,
    publish: Callable[[str], None],
    local_search: Callable[..., tuple[bytes | None, dict]],
) -> tuple[bytes | None, dict]:
    """Stop at adequate diversity, or keep the strongest verified available alignment."""
    fallback = bool(os.getenv("PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE"))
    host = os.getenv("PROTEINLAB_CASP_COLABFOLD_URL")
    remaining = context.remaining_seconds()
    deadline = monotonic() + (32 if remaining is None else min(32, remaining * 0.32))
    sources = ["local", *(["fallback"] if fallback else []), *(["colabfold"] if host else [])]
    attempts: list[dict] = []
    best: tuple[int, bytes, dict] | None = None
    incomplete = False
    for source in sources:
        context.checkpoint()
        publish("casp_search_sequences")
        try:
            if source == "colabfold":
                alignment, info = remote_alignment(sequence, work.parent, context, deadline)
                if alignment is not None:
                    publish("casp_build_alignment")
            else:
                report, info = (
                    local_search(sequence, work, context, source == "fallback", deadline)
                    if len(sources) > 1 else local_search(sequence, work, context)
                )
                alignment = None
                if report is not None:
                    publish("casp_build_alignment")
                    alignment = project_hits(sequence, report.decode("ascii"))
                    info = {**info, "report_sha256": sha256(report).hexdigest()}
        except (OSError, ValueError, subprocess.SubprocessError):
            alignment, info = None, {"status": "search-failed"}
        if alignment is None:
            status = info.get("status", "no-eligible-homologs")
            incomplete |= status not in {"no-eligible-homologs", "search-unconfigured"}
            attempts.append({"source": source, **info, "status": status})
            continue
        diversity = _diverse_rows(alignment)
        rows = alignment.count(b"\n>") + 1
        meta = {**info, "source": source, "rows": rows, "diverse_rows": diversity, "status": "searched"}
        if source == "colabfold" and diversity < _MIN_REMOTE_DIVERSITY:
            attempts.append({**meta, "status": "insufficient-diversity"})
            continue
        attempts.append(meta)
        if best is None or diversity > best[0]:
            best = diversity, alignment, meta
        if diversity >= _MIN_DIVERSE_ROWS:
            incomplete = False
            break
    provenance = {
        "search_release": search_release(),
        "attempts": attempts,
        "network_requests": sum(attempt.get("network_requests", 0) for attempt in attempts),
        "search_incomplete": incomplete,
    }
    if best is not None:
        return best[1], {**best[2], **provenance}
    last = attempts[-1]
    if last["status"] in {"no-eligible-homologs", "insufficient-diversity"}:
        last = {**last, "status": "search-incomplete" if incomplete else "no-eligible-homologs"}
    return None, {**last, **provenance}
