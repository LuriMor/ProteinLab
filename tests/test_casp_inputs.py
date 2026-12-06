"""Exact-query inputs, calibrated data boundaries and bounded fragment ranking."""

import json
from hashlib import sha256

import numpy as np
import pytest

from proteinlab.engine.casp.inputs import ALPHABET, _alignment, _secondary, prepare


def test_a3m_query_projection_redundancy_and_profile(tmp_path):
    path = tmp_path / "test.a3m"
    path.write_text(">query\nACdDE\n>copy\nACDE\n>variant\nAFDE\n>gapped\nA--E\n")
    profile, meta = _alignment(path, "ACDE")
    assert meta["rows_used"] == 4
    assert meta["effective_depth"] == pytest.approx(17 / 12)
    assert np.allclose(profile.sum(axis=1), 1)
    assert profile[1, ALPHABET.index("C")] == pytest.approx(4 / 7)
    assert profile[1, ALPHABET.index("F")] == pytest.approx(3 / 7)
    assert not profile.flags.writeable
    with pytest.raises(ValueError, match="exact query"):
        _alignment(path, "ACDF")


def test_ss2_exact_sequence_and_probability_validation(tmp_path):
    path = tmp_path / "test.ss2"
    path.write_text("# PSIPRED\n1 A C .7 .2 .1\n2 C H .1 .8 .1\n")
    assert _secondary(path, "AC").shape == (2, 3)
    with pytest.raises(ValueError, match="sequence"):
        _secondary(path, "AA")
    path.write_text("1 A C nan .2 .1\n2 C H .1 .8 .1\n")
    with pytest.raises(ValueError, match="probabilities"):
        _secondary(path, "AC")


def test_empirical_fragments_hash_units_and_homolog_rejection(tmp_path):
    path = tmp_path / "fragments.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "empirical-fragments-v1",
                "fragments": [
                    {
                        "id": "safe-1",
                        "sequence": "ACD",
                        "phi_degrees": [-60, -70, -80],
                        "psi_degrees": [-40, -30, -20],
                        "omega_degrees": [180, 180, 180],
                        "provenance": {"pdb_id": "safe", "residue_start": 1},
                    },
                ],
            }
        )
    )
    digest = sha256(path.read_bytes()).hexdigest()
    prepared = prepare("WWWWWW", fragment_path=path, fragment_sha256=digest, use_local_cache=False)
    assert len(prepared.fragments) == 4
    assert prepared.fragments[0].angles[0, 0] == pytest.approx(-np.pi / 3)
    assert prepared.provenance["network_requests"] == 0
    homolog = prepare("ACD", fragment_path=path, fragment_sha256=digest, use_local_cache=False)
    assert homolog.fragments == ()
    assert homolog.provenance["fragments"]["excluded_source_ids"] == ["safe"]
    with pytest.raises(ValueError, match="checksum"):
        prepare("WWWWWW", fragment_path=path, fragment_sha256="0" * 64, use_local_cache=False)


def test_real_psipred_confidences_need_not_sum_to_one(tmp_path):
    path = tmp_path / "actual.ss2"
    path.write_text("1 N C .999 .000 .003\n2 L C .643 .024 .293\n")
    values = _secondary(path, "NL")
    assert np.allclose(values.sum(axis=1), 1)
    assert values[1, 0] == pytest.approx(0.643 / 0.960)
    path.write_text("1 N C 0 0 0\n2 L C .643 .024 .293\n")
    with pytest.raises(ValueError, match="positive total"):
        _secondary(path, "NL")


def test_hhsearch_projection_preserves_query_columns(tmp_path):
    from proteinlab.engine.casp.inputs import _homology_rows
    from proteinlab.engine.rosetta_cm import Alignment

    hit = Alignment("donor", 99, 1e-5, 2, 1, "C-DE", "CFD-")
    a3m = _homology_rows("ACDEG", [hit])
    assert a3m == ">query\nACDEG\n>donor\n-CD--\n"
    path = tmp_path / "projected.a3m"
    path.write_text(a3m)
    profile, meta = _alignment(path, "ACDEG")
    assert profile.shape == (5, 20)
    assert meta["rows_used"] == 2


def test_sealed_preparation_bypasses_automatic_inputs(monkeypatch, tmp_path):
    from proteinlab.engine.casp import inputs

    def forbidden(*args):
        raise AssertionError("automatic inputs must remain disabled")

    monkeypatch.setattr(inputs, "_local_alignment", forbidden)
    monkeypatch.setattr(inputs, "_local_secondary", forbidden)
    monkeypatch.setattr(inputs, "DEFAULT_FRAGMENT_PATH", tmp_path / "absent.json")
    result = inputs.prepare("ACDEFG", use_local_cache=False)
    assert result.profile is None
    assert result.secondary is None
    assert result.fragments == ()
