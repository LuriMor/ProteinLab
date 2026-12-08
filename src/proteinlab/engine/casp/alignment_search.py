"""Prepare a query-anchored MSA with a configured local BLAST+ sequence database."""

import math
import os
import subprocess
from pathlib import Path
from time import monotonic

from proteinlab.engine.casp.pair_inference import ALPHABET, MAX_ROWS
from proteinlab.engine.contracts import ExecutionContext

MAX_E_VALUE = 0.001
MIN_QUERY_COVERAGE = 0.65
_MAX_REPORT_BYTES = 1024 * 1024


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
    sequence: str, work: Path, context: ExecutionContext
) -> tuple[bytes | None, dict]:
    database = os.getenv("PROTEINLAB_CASP_BLAST_DATABASE")
    release = os.getenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE")
    if not database or not release:
        return None, {"status": "search-unconfigured"}
    if not Path(database).is_absolute():
        raise ValueError("The BLAST database prefix must be absolute")
    executable = os.getenv("PROTEINLAB_CASP_BLASTP", "blastp")
    task = "blastp-short" if len(sequence) < 30 else "blastp"
    metadata = {"method": task, "database_release": release, "network_requests": 0}
    limit = context.remaining_seconds()
    allowance = 20.0 if limit is None else min(20.0, limit / 5)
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
