"""Legacy report projection rejects misanchored/gapped/truncated inputs."""

import pytest

from proteinlab.engine.casp.blast_alignment import parse_blast_text, project_blast_text


def report(body):
    return (
        "BLASTP 2.2.26 [Sep-21-2011]\nQuery= query\n (6 letters)\n"
        + body
        + "\nMatrix: BLOSUM62\neffective search space used: 123\n"
    )


def hsp(identifier="donor", e="1e-8", query="ACD-EF", subject="AFDGE-", qs=1, ss=10):
    qe = qs + len(query.replace("-", "")) - 1
    se = ss + len(subject.replace("-", "")) - 1
    return (
        f">{identifier}\n Score = 50 bits (120), Expect = {e}, Method: stats\n"
        f"Query: {qs} {query} {qe}\n       +++ +\nSbjct: {ss} {subject} {se}\n"
    )


def test_projection_insertions_deletions_and_iteration():
    text = report(
        "Results from round 1\n"
        + hsp("first")
        + "Results from round 2\n"
        + hsp("second", subject="AYDGE-")
    )
    projection = project_blast_text(text, "ACDEFG")
    assert projection.rows == (("query", "ACDEFG"), ("second", "AYDE--"))
    assert projection.provenance["final_iteration"] == 2
    first = project_blast_text(text, "ACDEFG", iteration=1)
    assert first.rows[-1] == ("first", "AFDE--")
    with pytest.raises(ValueError, match="iteration"):
        project_blast_text(text, "ACDEFG", iteration=3)


def test_gates_deduplication_and_exact_query_duplicate():
    text = report(
        hsp("copy1")
        + hsp("copy2")
        + hsp("weak", e=".1")
        + hsp("short", query="ACD", subject="AFD")
        + hsp("exact", query="ACDEFG", subject="ACDEFG")
    )
    projection = project_blast_text(text, "ACDEFG")
    assert len(projection.rows) == 2
    assert projection.provenance["eligible_subjects"] == 3
    assert projection.provenance["distinct_eligible_projected_rows_including_query"] == 2


def test_misanchored_truncated_and_nonfinite_report_rejected():
    with pytest.raises(ValueError, match="exact submitted"):
        parse_blast_text(report(hsp(query="ACD-EY")), "ACDEFG")
    with pytest.raises(ValueError, match="incomplete"):
        parse_blast_text(report(hsp()).replace("Matrix: BLOSUM62", ""), "ACDEFG")
    with pytest.raises(ValueError, match="nonnegative"):
        parse_blast_text(report(hsp(e="nan")), "ACDEFG")
    with pytest.raises(ValueError, match="Unpaired"):
        parse_blast_text(report(hsp().split("Sbjct:")[0]), "ACDEFG")


def test_terminal_offset_and_ambiguous_subject():
    projection = project_blast_text(report(hsp(query="CDEFG", subject="CDEXG", qs=2)), "ACDEFG")
    assert projection.rows[-1] == ("donor", "-CDEXG")
    assert projection.hits[0].query_start == 2
