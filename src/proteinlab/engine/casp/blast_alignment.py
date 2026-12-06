"""Strict local projection of retained BLASTP/PSI-BLAST legacy pairwise reports.

Consumes sequence alignments only. No database searches, network requests or
experimental target coordinates are implicit. Database provenance is supplied
separately; a report date alone never certifies historical eligibility.
"""

import re
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from proteinlab.engine.contracts import normalize_sequence

_STANDARD = frozenset("ACDEFGHIKLMNPQRSTVWY")
_SCORE = re.compile(r"^\s*Score\s*=.*?Expect(?:\(\d+\))?\s*=\s*([^,\s]+)")
_ROW = re.compile(r"^(Query|Sbjct):?\s+(\d+)\s+([A-Za-z*\-]+)\s+(\d+)\s*$")
_ROUND = re.compile(r"^Results from round (\d+)\s*$")


@dataclass(frozen=True, slots=True)
class BlastHit:
    identifier: str
    iteration: int
    e_value: float
    query_start: int
    subject_start: int
    query_aligned: str
    subject_aligned: str

    @property
    def paired_residues(self) -> int:
        return sum(
            a != "-" and b in _STANDARD
            for a, b in zip(self.query_aligned, self.subject_aligned, strict=True)
        )


@dataclass(frozen=True, slots=True)
class BlastProjection:
    sequence: str
    rows: tuple[tuple[str, str], ...]
    hits: tuple[BlastHit, ...]
    provenance: dict

    def a3m(self) -> str:
        return "".join(f">{identifier}\n{row}\n" for identifier, row in self.rows)


def _e_value(value: str) -> float:
    result = float("1" + value if value.lower().startswith("e") else value)
    if not isfinite(result) or result < 0:
        raise ValueError("BLAST E-values must be finite and nonnegative")
    return result


def parse_blast_text(report: str, sequence: str) -> tuple[BlastHit, ...]:
    """Validate all reported HSP query anchors and paired alignment coordinates.

    Supports BLASTP2.2.26 legacy pairwise reports, including PSI-BLAST iteration
    sections. Refuses truncated HSPs, masked/changed query letters and multiquery
    reports. Unknown subject residue letters remain unknown during projection.
    """
    sequence = normalize_sequence(sequence)
    if not report.startswith("BLASTP 2.2.26"):
        raise ValueError("Expected supported BLASTP2.2.26 pairwise report")
    if len(re.findall(r"^Query=", report, re.MULTILINE)) != 1:
        raise ValueError("Expected exactly one BLAST query")
    length = re.search(r"^\s*\((\d+) letters\)", report, re.MULTILINE)
    if length is None or int(length.group(1)) != len(sequence):
        raise ValueError("BLAST query length disagrees with exact sequence")
    if "Matrix: BLOSUM62" not in report or "effective search space used:" not in report:
        raise ValueError("BLAST report is incomplete or has unsupported matrix")
    hits = []
    iteration = 1
    identifier = None
    current = None
    pending = None

    def finish():
        nonlocal current
        if pending is not None:
            raise ValueError("Unpaired BLAST query/subject row")
        if current is None:
            return
        if not current["q"]:
            raise ValueError("BLAST HSP score has no alignment rows")
        hits.append(
            BlastHit(
                current["id"],
                current["iteration"],
                current["e"],
                current["qs"],
                current["ss"],
                "".join(current["q"]),
                "".join(current["s"]),
            )
        )
        current = None

    for line in report.splitlines():
        match = _ROUND.match(line)
        if match:
            finish()
            new_iteration = int(match.group(1))
            if new_iteration < iteration:
                raise ValueError("BLAST iteration order is not monotonic")
            iteration = new_iteration
            identifier = None
            continue
        if line.startswith(">"):
            finish()
            identifier = line[1:].split()[0]
            continue
        match = _SCORE.match(line)
        if match:
            finish()
            if identifier is None:
                raise ValueError("BLAST HSP has no subject identifier")
            current = {
                "id": identifier,
                "iteration": iteration,
                "e": _e_value(match.group(1)),
                "q": [],
                "s": [],
                "qs": None,
                "ss": None,
                "qe": None,
                "se": None,
            }
            continue
        match = _ROW.match(line)
        if match is None:
            continue
        if current is None:
            raise ValueError("BLAST alignment row has no HSP score")
        kind, start, aligned, end = match.groups()
        start, end = int(start), int(end)
        if start < 1 or end != start + len(aligned.replace("-", "")) - 1:
            raise ValueError("BLAST alignment endpoints disagree with residues")
        if kind == "Query":
            if pending is not None:
                raise ValueError("Missing BLAST subject row")
            letters = aligned.replace("-", "")
            if sequence[start - 1 : end] != letters:
                raise ValueError("BLAST HSP query letters differ from exact submitted sequence")
            if current["qe"] is not None and start != current["qe"] + 1:
                raise ValueError("Discontinuous BLAST query coordinates")
            if current["qs"] is None:
                current["qs"] = start
            current["qe"] = end
            pending = aligned
        else:
            if pending is None or len(pending) != len(aligned):
                raise ValueError("BLAST query/subject columns do not match")
            if current["se"] is not None and start != current["se"] + 1:
                raise ValueError("Discontinuous BLAST subject coordinates")
            if current["ss"] is None:
                current["ss"] = start
            current["se"] = end
            current["q"].append(pending)
            current["s"].append(aligned)
            pending = None
    finish()
    return tuple(hits)


def project_blast_text(
    report: str,
    sequence: str,
    *,
    max_e_value: float = 0.001,
    min_query_coverage: float = 0.65,
    max_rows: int = 256,
    iteration: int | None = None,
) -> BlastProjection:
    """Select final-iteration HSPs and produce exact-query, gap-aware A3M rows.

    One best qualifying HSP is retained per subject. Distinct subject IDs with
    identical projected rows are collapsed, including exact query duplicates.
    The row limit is applied after E-value ranking, not database output order.
    """
    sequence = normalize_sequence(sequence)
    if (
        not isfinite(max_e_value)
        or max_e_value < 0
        or not isfinite(min_query_coverage)
        or not 0 < min_query_coverage <= 1
    ):
        raise ValueError("Invalid BLAST significance/coverage gates")
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("BLAST row limit must be a positive integer")
    hits = parse_blast_text(report, sequence)
    rounds = [
        int(value) for value in re.findall(r"^Results from round (\d+)\s*$", report, re.MULTILINE)
    ]
    final = max(rounds, default=1) if iteration is None else iteration
    if type(final) is not int or final not in (rounds or [1]):
        raise ValueError("Requested BLAST iteration is not present in report")
    final_hits = [hit for hit in hits if hit.iteration == final]
    eligible = [
        hit
        for hit in final_hits
        if hit.e_value <= max_e_value and hit.paired_residues / len(sequence) >= min_query_coverage
    ]
    ranked = sorted(eligible, key=lambda hit: (hit.e_value, -hit.paired_residues, hit.identifier))
    chosen = []
    rows = [("query", sequence)]
    seen_subjects = set()
    seen_rows = {sequence}
    for hit in ranked:
        if hit.identifier in seen_subjects:
            continue
        seen_subjects.add(hit.identifier)
        row = ["-"] * len(sequence)
        position = hit.query_start - 1
        for query, subject in zip(hit.query_aligned, hit.subject_aligned, strict=True):
            if query != "-":
                row[position] = subject if subject in _STANDARD or subject == "-" else "X"
                position += 1
        projected = "".join(row)
        if projected in seen_rows:
            continue
        seen_rows.add(projected)
        if len(rows) >= max_rows:
            continue
        rows.append((hit.identifier, projected))
        chosen.append(hit)
    provenance = {
        "method": "BLASTP2.2.26 exact-query HSP projection",
        "report_sha256": sha256(report.encode()).hexdigest(),
        "final_iteration": final,  # compatibility alias for selected iteration
        "selected_iteration": final,
        "reported_final_iteration": max(rounds, default=1),
        "iteration_policy": "last reported" if iteration is None else "explicit",
        "total_hsps": len(hits),
        "final_iteration_hsps": len(final_hits),
        "eligible_hsps": len(eligible),
        "eligible_subjects": len({h.identifier for h in eligible}),
        "distinct_eligible_projected_rows_including_query": len(seen_rows),
        "rows_used_including_query": len(rows),
        "row_limit": max_rows,
        "max_e_value": max_e_value,
        "min_query_coverage": min_query_coverage,
        "unknown_subject_residues": "converted to X; gaps retained",
        "historical_eligibility": "not established by parser; verify source snapshot separately",
    }
    return BlastProjection(sequence, tuple(rows), tuple(chosen), provenance)
