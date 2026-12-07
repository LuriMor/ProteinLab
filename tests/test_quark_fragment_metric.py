"""Verify strict variable-span intake and one vote per screened donor PDB."""

from bz2 import compress
from hashlib import sha256
from math import cos, sin

import numpy as np
import pytest

from proteinlab.research.quark_fragment_metric import prepare_quark_fragment_metric

QUERY = "AAAAAA"
WIDTH = 5
CHAINS = ("1aaaA", "1aaaB", "2aaaA", "3aaaA", "4aaaA", "5aaaA")


def bank_text():
    lines = []
    for start in range(len(QUERY) - WIDTH + 1):
        for rank in range(200):
            chain = CHAINS[rank % len(CHAINS)]
            lines.append(f"{chain} {start} 0.0 {start} {rank}\n")
            for index in range(start, start + WIDTH):
                ca = (3.6 * index, 1.2 * sin(index), 0.8 * cos(index))
                lines.append(f"A {ca[0]} {ca[1]} {ca[2]} C " + "0 " * 12 + "\n")
    return "".join(lines).encode("ascii")


def intake(text, **options):
    bank = compress(text)
    arguments = {
        "width": WIDTH,
        "bank_sha256": sha256(bank).hexdigest(),
        "bank_query_sha256": sha256(QUERY.encode()).hexdigest(),
        "denied_pdbs": {"1AAA"},
    }
    arguments.update(options)
    return prepare_quark_fragment_metric(QUERY, bank, **arguments)


def test_variable_span_metric_counts_pdbs_after_whole_pdb_exclusion():
    metric, receipt = intake(bank_text())
    assert metric.sequence == QUERY
    assert receipt["width"] == WIDTH
    assert receipt["packet_sha256"] == metric.packet_sha256
    assert receipt["retained_windows"] == 264
    assert receipt["retained_donor_pdbs"] == 4
    assert receipt["covered_query_sites"] == len(QUERY)
    assert metric.support[0, -1] == 4
    assert metric.expected[0, -1] == pytest.approx(
        np.linalg.norm((18, 1.2 * sin(5), 0.8 * (cos(5) - 1)))
    )


def test_variable_span_metric_rejects_malformed_or_incomplete_banks():
    valid = bank_text()
    first, separator, remainder = valid.partition(b"\n")
    repeated = valid.replace(b"1aaaB 0 0.0 0 1\n", first + separator, 1)
    wrong_mapping = remainder.replace(
        b"A 3.6 " + str(1.2 * sin(1)).encode(), b"A 3.7 " + str(1.2 * sin(1)).encode(), 1
    )
    for text, error in (
        (valid[:-5], "Invalid QUARK donor residue row"),
        (valid + b"\n", "Trailing data"),
        (repeated, "repeated QUARK bank window"),
        (first + separator + wrong_mapping, "Conflicting coordinates"),
    ):
        with pytest.raises(ValueError, match=error):
            intake(text, denied_pdbs={"9ZZZ"})


def test_variable_span_metric_rejects_mismatched_query_bank_and_screen():
    text = bank_text()
    for supplied, error in (
        ({"bank_query_sha256": "0" * 64}, "query digest"),
        ({"bank_sha256": "0" * 64}, "checksum"),
        ({"denied_pdbs": ()}, "whole-PDB screen"),
        ({"width": 21}, "width must be"),
    ):
        with pytest.raises(ValueError, match=error):
            intake(text, **supplied)
