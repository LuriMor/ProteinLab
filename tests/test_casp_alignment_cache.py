"""Exact-query retained cache intake validates source, provenance and isolation."""

import json
from hashlib import sha256

import numpy as np
import pytest

from proteinlab.engine.casp import alignment_cache, inputs
from proteinlab.engine.casp.blast_alignment import project_blast_text
from proteinlab.engine.contracts import ExecutionContext


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    sequence = "ACDEFG"
    report = (
        "BLASTP 2.2.26 [Sep-21-2011]\nQuery= query\n (6 letters)\n"
        ">subject\n Score = 50 bits (120), Expect = 1e-8\n"
        "Query: 1 ACDEFG 6\nSbjct: 11 AFDEFG 16\n"
        "Matrix: BLOSUM62\neffective search space used: 123\n"
    )
    query_path = tmp_path / "query.fasta"
    query_path.write_text(">query\n" + sequence + "\n")
    report_path = tmp_path / "blast.out"
    report_path.write_text(report)
    packet = tmp_path / "profile.a3m"
    packet.write_text(project_blast_text(report, sequence, iteration=1).a3m())
    key = sha256(sequence.encode()).hexdigest()
    record = {
        "kind": "retained-blastp2.2.26",
        "query_sha256": key,
        "query_fasta_path": str(query_path),
        "query_fasta_sha256": sha256(query_path.read_bytes()).hexdigest(),
        "alignment_path": str(packet),
        "alignment_sha256": sha256(packet.read_bytes()).hexdigest(),
        "report_path": str(report_path),
        "report_sha256": sha256(report_path.read_bytes()).hexdigest(),
        "database": {
            "name": "synthetic-NR",
            "snapshot": "synthetic2013",
            "snapshot_date": "2013-02-28",
            "source_url": "https://example.invalid/nr",
            "archive_sha256": "0" * 64,
            "eligibility": "synthetic test only",
        },
        "tool": {"name": "BLASTP", "version": "2.2.26", "binary_sha256": "1" * 64},
        "projection": {
            "iteration": 1,
            "max_e_value": 0.001,
            "min_query_coverage": 0.65,
            "max_rows": 256,
        },
    }
    path = tmp_path / "index.json"
    index = {"schema": alignment_cache.INDEX_SCHEMA, "records": {key: record}}
    path.write_text(json.dumps(index))
    monkeypatch.setenv("PROTEINLAB_CASP_ALIGNMENT_INDEX", str(path))
    monkeypatch.setattr(alignment_cache, "require_scientific_storage", lambda _: None)
    return sequence, path, index, record, packet, report_path


def test_verified_immutable_packet_and_exact_query_lookup(indexed):
    sequence, _, _, _, packet, _ = indexed
    data, meta = alignment_cache.retained_alignment(sequence, ExecutionContext())
    assert data == packet.read_bytes()
    assert meta["status"] == "cached-retained-profile"
    assert meta["network_requests"] == 0
    packet.write_text("modified after intake")
    assert data.startswith(b">query\nACDEFG")
    missing, meta = alignment_cache.retained_alignment("ACDEFA", ExecutionContext())
    assert missing is None
    assert meta["status"] == "no-exact-query"


def test_hash_and_gate_replay_fail_closed(indexed):
    sequence, path, index, record, packet, _ = indexed
    packet.write_text(">query\nACDEFG\n>other\nYYYYYY\n")
    record["alignment_sha256"] = sha256(packet.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    data, meta = alignment_cache.retained_alignment(sequence, ExecutionContext())
    assert data is None
    assert "reproduce" in meta["reason"]
    record["projection"]["max_e_value"] = 1
    path.write_text(json.dumps(index))
    assert (
        alignment_cache.retained_alignment(sequence, ExecutionContext())[1]["status"] == "rejected"
    )


def test_storage_boundary_and_source_provenance_required(indexed, monkeypatch):
    sequence, path, index, record, _, _ = indexed
    del record["database"]["archive_sha256"]
    path.write_text(json.dumps(index))
    assert alignment_cache.retained_alignment(sequence, ExecutionContext())[0] is None

    def reject(_):
        raise OSError("outside E: volume")

    monkeypatch.setattr(alignment_cache, "require_scientific_storage", reject)
    assert (
        alignment_cache.retained_alignment(sequence, ExecutionContext())[1]["reason"]
        == "outside E: volume"
    )


def test_normal_prepare_prefers_retained_and_sealed_bypasses(indexed, monkeypatch, tmp_path):
    sequence = indexed[0]
    monkeypatch.setattr(inputs, "DEFAULT_FRAGMENT_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(
        inputs, "_local_secondary", lambda *_: (None, {"status": "disabled-for-test"})
    )

    def forbidden(*_):
        raise AssertionError("valid retained profile must bypass shallow HHsearch")

    monkeypatch.setattr(inputs, "_local_alignment", forbidden)
    prepared = inputs.prepare(sequence)
    assert prepared.provenance["alignment"]["status"] == "cached-retained-profile"
    assert prepared.profile.shape == (6, 20)
    assert np.allclose(prepared.profile.sum(axis=1), 1)
    assert inputs.prepare(sequence, use_local_cache=False).profile is None


def test_loose_cache_compatibility_after_receipt_rejection(indexed, monkeypatch, tmp_path):
    sequence, path, index, record, packet, _ = indexed
    record["report_sha256"] = "0" * 64
    path.write_text(json.dumps(index))
    loose_dir = tmp_path / ".local/casp-input-cache"
    loose_dir.mkdir(parents=True)
    loose = loose_dir / f"{sha256(sequence.encode()).hexdigest()}.a3m"
    loose.write_bytes(packet.read_bytes())
    monkeypatch.setattr(inputs, "SCIENTIFIC_MOUNT", tmp_path)
    monkeypatch.setattr(inputs, "require_scientific_storage", lambda _: None)
    monkeypatch.setattr(inputs, "DEFAULT_FRAGMENT_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(
        inputs, "_local_secondary", lambda *_: (None, {"status": "disabled-for-test"})
    )
    prepared = inputs.prepare(sequence)
    assert prepared.provenance["alignment"]["status"] == "cached-unverified-alignment"
    assert prepared.provenance["alignment"]["retained_intake"]["status"] == "rejected"
    assert "unknown" in prepared.provenance["alignment"]["database_date"]


def test_retained_validation_skips_when_budget_is_too_short(indexed):
    sequence = indexed[0]
    data, meta = alignment_cache.retained_alignment(
        sequence, ExecutionContext(remaining_seconds=lambda: 0.1)
    )
    assert data is None
    assert meta["status"] == "skipped"


def test_full_source_query_is_verified_beyond_report_hsp_anchors(indexed):
    sequence, path, index, record, _, _ = indexed
    query_path = path.parent / "query.fasta"
    query_path.write_text(">query\nACDEFA\n")
    record["query_fasta_sha256"] = sha256(query_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    data, meta = alignment_cache.retained_alignment(sequence, ExecutionContext())
    assert data is None
    assert "source query FASTA" in meta["reason"]
