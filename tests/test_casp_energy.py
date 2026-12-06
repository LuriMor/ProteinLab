from math import radians

import numpy as np
import pytest

from proteinlab.engine.casp import energy
from proteinlab.engine.casp.energy import TERMS, BatchEnergy, DistanceRestraint
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.geometry import Torsions, build_backbone

SEQUENCE = "GMEKIVAPDRAQTRAA"


def _backbones():
    extended = build_backbone(SEQUENCE)
    n = len(SEQUENCE)
    helix = build_backbone(
        SEQUENCE,
        Torsions(
            (None,) + (radians(-62),) * (n - 1),
            (radians(-42),) * (n - 1) + (None,),
            extended.torsions.omega,
        ),
    )
    return extended, helix


def _batch(models):
    xyz = np.stack([m.coordinates for m in models])
    centers = np.array(
        [
            [
                center if center is not None else xyz[row, i, 1]
                for i, center in enumerate(m.sidechain_centers)
            ]
            for row, m in enumerate(models)
        ]
    )
    torsions = np.array(
        [np.column_stack((m.torsions.phi, m.torsions.psi)) for m in models], dtype=float
    )
    return xyz, centers, torsions


def test_casp_batch_matches_scalar_terms_and_chunked_result(monkeypatch):
    models = _backbones()
    inputs = _batch(models)
    batch = BatchEnergy(SEQUENCE, "cpu")
    scalar = MolecularEvaluator(SEQUENCE)
    reference = [scalar.evaluate(model).objective for model in models]
    assert all(value is not None for value in reference)
    assert reference[1].weighted_components["hbond"] < 0
    values = batch.evaluate(*inputs)
    expected = [[value.weighted_components[name] for name in TERMS[:-1]] for value in reference]
    np.testing.assert_allclose(values[:, :-1], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(values[:, -1], 0)
    monkeypatch.setattr(energy, "PAIR_CHUNK", 29)
    monkeypatch.setattr(energy, "BATCH_CHUNK", 1)
    np.testing.assert_allclose(batch.evaluate(*inputs), values, rtol=1e-12, atol=1e-12)


def test_casp_gate_and_restraint_distances_are_row_local():
    xyz, centers, torsions = _batch(_backbones())
    clean_xyz = xyz.copy()
    xyz[1, -1, 0] = xyz[1, 0, 0]
    r = np.linalg.norm(clean_xyz[:, 0, 1] - clean_xyz[:, -1, 1], axis=1)
    restraint = DistanceRestraint(0, len(SEQUENCE) - 1, r[0], 2)
    batch = BatchEnergy(SEQUENCE, "cpu")
    values = batch.evaluate(xyz, centers, torsions, (restraint,))
    assert np.isfinite(values[0]).all() and np.isinf(values[1, 0])
    np.testing.assert_allclose(values[:, -1], 0.5 * ((r - r[0]) / 2) ** 2)
    with pytest.raises(ValueError, match="restraint"):
        batch.evaluate(xyz, centers, torsions, (DistanceRestraint(0, 1, 5, 0),))
    with pytest.raises(ValueError, match="batch shape"):
        batch.evaluate(xyz[:, :-1], centers, torsions)


def test_casp_cuda_backend_when_available():
    try:
        cuda = BatchEnergy(SEQUENCE, "cuda")
    except RuntimeError as error:
        if BatchEnergy(SEQUENCE).device == "cpu":
            pytest.skip(str(error))
        raise
    xyz, centers, torsions = _batch(_backbones())
    restraint = DistanceRestraint(0, len(SEQUENCE) - 1, 8.2, 1.5)
    expected = BatchEnergy(SEQUENCE, "cpu").evaluate(xyz, centers, torsions, (restraint,))
    actual = cuda.evaluate(xyz, centers, torsions, (restraint,))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert (cuda.peak_vram_bytes or 0) > 0


def test_casp_auto_falls_back_to_numpy_without_cupy(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "cupy", None)
    engine = BatchEnergy("G", "auto")
    assert engine.device == "cpu"
    assert engine.peak_vram_bytes is None
    xyz, centers, torsions = _batch((build_backbone("G"),))
    np.testing.assert_array_equal(engine.evaluate(xyz, centers, torsions), 0)
    with pytest.raises(RuntimeError, match="requires the optional CuPy runtime"):
        BatchEnergy("G", "cuda")
