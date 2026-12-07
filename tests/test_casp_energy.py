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


def test_cpu_pair_distances_match_dense_fp64_reduction_on_strided_coordinates():
    scorer = BatchEnergy(SEQUENCE, "cpu")
    rng = np.random.default_rng(8716)
    xyz = rng.normal(size=(6, 10, 6))[::2, ::-2, ::-2]
    xyz[0, 1] *= [2**27, 1, 1]
    xyz[1, 2] = [np.inf, 0, 0]
    i, j = np.triu_indices(xyz.shape[1], 1)
    delta = xyz[:, i] - xyz[:, j]
    expected = np.sqrt((delta * delta).sum(axis=-1))
    actual = scorer._pair_distances(xyz, i, j)
    assert actual.strides == expected.strides
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("strided", [False, True])
def test_hbond_singular_neighbor_is_rejected_only_inside_strict_cutoff(strided):
    scorer = BatchEnergy("AAAA", "cpu")
    cutoff = scorer._parameters["hbond_ca_cutoff_angstrom"]
    coordinates = np.zeros((4, 4, 4, 6))[..., ::-2] if strided else np.zeros((4, 4, 4, 3))
    coordinates[:, :, 1, 0] = [0, 100, cutoff, 300]
    coordinates[:, :, 2, 2] = 1
    coordinates[0, 2, 1, 0] = np.nextafter(cutoff, np.inf)
    coordinates[2:, 2, 1, 0] = np.nextafter(cutoff, -np.inf)
    # The only in-range interaction has N coincident with the acceptor O.
    # The last row instead has a singular preceding C-O direction.
    coordinates[3, 2, 0, 2] = 2
    coordinates[3, 1, 2, 2] = 0
    np.testing.assert_array_equal(scorer._hbond_score(coordinates), [0, 0, np.inf, np.inf])


def test_casp_cuda_backend_when_available(monkeypatch):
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

    fused = BatchEnergy(SEQUENCE, "cuda", fuse_cuda_distances=True)
    np.testing.assert_array_equal(fused.evaluate(xyz, centers, torsions, (restraint,)), actual)
    details = fused.cuda_indexed_distance_provenance
    if details["status"] == "ready":
        assert details["order"] in ("xyz", "xzy")
        assert details["fused_calls"] > 0 and details["dense_calls"] == 0
        monkeypatch.setattr(type(fused._cuda_distances), "_policy", lambda _: (-1, ()))
        np.testing.assert_array_equal(fused.evaluate(xyz, centers, torsions, (restraint,)), actual)
        fallback = fused.cuda_indexed_distance_provenance
        assert fallback["status"] == "accelerator_or_device_changed"
        assert fallback["fused_calls"] == details["fused_calls"] and fallback["dense_calls"] > 0
    else:
        assert details["order"] is None
        assert details["fused_calls"] == 0 and details["dense_calls"] > 0


def test_casp_auto_falls_back_to_numpy_without_cupy(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "cupy", None)
    engine = BatchEnergy("G", "auto")
    assert engine.device == "cpu"
    assert engine.peak_vram_bytes is None
    xyz, centers, torsions = _batch((build_backbone("G"),))
    np.testing.assert_array_equal(engine.evaluate(xyz, centers, torsions), 0)
    requested = BatchEnergy("G", "auto", fuse_cuda_distances=True, fuse_cuda_hbond=True)
    np.testing.assert_array_equal(requested.evaluate(xyz, centers, torsions), 0)
    assert requested.cuda_indexed_distance_provenance == {
        "status": "not_cuda",
        "order": None,
        "fused_calls": 0,
        "dense_calls": 0,
    }
    assert requested.cuda_hbond_provenance == {
        "status": "not_cuda",
        "order": None,
        "fused_chunks": 0,
        "dense_chunks": 0,
    }
    with pytest.raises(RuntimeError, match="requires the optional CuPy runtime"):
        BatchEnergy("G", "cuda")


def test_cuda_hbond_fusion_uses_independent_dense_fallback(monkeypatch):
    try:
        baseline = BatchEnergy(SEQUENCE, "cuda")
    except RuntimeError as error:
        if BatchEnergy(SEQUENCE).device == "cpu":
            pytest.skip(str(error))
        raise
    xyz, centers, torsions = _batch(_backbones())
    requested = BatchEnergy(SEQUENCE, "cuda", fuse_cuda_distances=True, fuse_cuda_hbond=True)
    expected = baseline.evaluate(xyz, centers, torsions)
    actual = requested.evaluate(xyz, centers, torsions)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    initial = requested.cuda_hbond_provenance
    if initial["status"] != "ready":
        assert initial["order"] is None
        assert initial["fused_chunks"] == 0 and initial["dense_chunks"] > 0
        return
    assert initial["order"] == "xzy"
    assert initial["fused_chunks"] == 1 and initial["dense_chunks"] == 0

    # The scorer normally chunks at 64. Exercise the kernel's own width guard directly.
    wide = requested._xp.asarray(np.tile(xyz, (33, 1, 1, 1)))
    np.testing.assert_array_equal(
        requested._hbond_score(wide).get(), baseline._hbond_score(wide).get()
    )
    out_of_envelope = requested.cuda_hbond_provenance
    assert out_of_envelope["status"] == "ready"
    assert out_of_envelope["fused_chunks"] == 1 and out_of_envelope["dense_chunks"] == 1

    indexed = requested.cuda_indexed_distance_provenance
    monkeypatch.setattr(type(requested._cuda_hbond), "_policy", lambda _: (-1, ()))
    actual = requested.evaluate(xyz, centers, torsions)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    fallback = requested.cuda_hbond_provenance
    assert fallback["status"] == "accelerator_or_device_changed"
    assert fallback["fused_chunks"] == 1 and fallback["dense_chunks"] == 2
    if indexed["status"] == "ready":
        assert requested.cuda_indexed_distance_provenance["fused_calls"] > indexed["fused_calls"]

    monkeypatch.setattr(type(requested._cuda_hbond), "_qualifies", lambda *_: False)
    rejected = BatchEnergy(SEQUENCE, "cuda", fuse_cuda_hbond=True)
    actual = rejected.evaluate(xyz, centers, torsions)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert rejected.cuda_hbond_provenance == {
        "status": "qualification_failed",
        "order": None,
        "fused_chunks": 0,
        "dense_chunks": 1,
    }


@pytest.mark.parametrize("pair_chunk", [29, 8192])
def test_casp_sparse_is_bitwise_dense_for_finite_mixed_batch(monkeypatch, pair_chunk):
    xyz, centers, torsions = _batch(_backbones())
    rng = np.random.default_rng(42)
    # Include valid distances, severe clashing rows and nonzero WCA scores.
    perturbations = rng.normal(0, 0.3, (64, *xyz.shape[1:]))
    xyz = np.tile(xyz, (32, 1, 1, 1)) + perturbations
    xyz[0, -1, 0] = xyz[0, 0, 0]
    centers = np.tile(centers, (32, 1, 1))
    torsions = np.tile(torsions, (32, 1, 1))
    dense = BatchEnergy(SEQUENCE, "cpu", steric="dense")
    sparse = BatchEnergy(SEQUENCE, "cpu", steric="sparse")
    monkeypatch.setattr(energy, "PAIR_CHUNK", pair_chunk)
    expected = dense.evaluate(xyz, centers, torsions)
    assert np.isinf(expected[:, 0]).any()
    assert ((expected[:, 0] > 0) & np.isfinite(expected[:, 0])).any()
    np.testing.assert_array_equal(sparse.evaluate(xyz, centers, torsions), expected)


def test_casp_sparse_preserves_exact_hard_and_soft_boundaries():
    dense = BatchEnergy("AAAA", "cpu", steric="dense")
    sparse = BatchEnergy("AAAA", "cpu", steric="sparse")
    i, j, vdw, hard = dense._steric
    first, second = i[0], j[0]
    distances = [
        np.nextafter(hard[0], -np.inf),
        hard[0],
        np.nextafter(hard[0], np.inf),
        np.nextafter(vdw[0], -np.inf),
        vdw[0],
        np.nextafter(vdw[0], np.inf),
    ]
    xyz = np.zeros((len(distances), 16, 3))
    xyz[:, :, 0] = 100 * np.arange(16)
    xyz[:, first, 0] = 0
    xyz[:, second, 0] = distances
    expected = dense._steric_score(xyz)
    assert np.isinf(expected[0]) and np.isfinite(expected[1:]).all()
    assert expected[3] > 0 and (expected[4:] == 0).all()
    np.testing.assert_array_equal(sparse._steric_score(xyz), expected)


def test_casp_sparse_preserves_reductions_for_dense_spatial_neighborhood():
    residues = 48
    spacing = 2.35
    rng = np.random.default_rng(58)
    positions = np.indices((6, 6, 6)).reshape(3, -1).T.astype(float) * spacing
    xyz = np.stack([rng.permutation(positions)[: residues * 4] for _ in range(3)])
    xyz[1] += np.array([-200, 112, 40])
    xyz[2] = xyz[2, :, [2, 1, 0]].T
    dense = BatchEnergy("A" * residues, "cpu", steric="dense")
    sparse = BatchEnergy("A" * residues, "cpu", steric="sparse")
    expected = dense._steric_score(xyz)
    assert ((expected > 0) & np.isfinite(expected)).all()
    np.testing.assert_array_equal(sparse._steric_score(xyz), expected)
    np.testing.assert_array_equal(sparse._steric_score(xyz[:1]), dense._steric_score(xyz[:1]))


def test_casp_default_steric_kernel_uses_measured_cpu_crossover():
    threshold = energy.SPARSE_STERIC_MIN_RESIDUES
    assert BatchEnergy("A" * (threshold - 1), "cpu").steric_kernel == "dense"
    assert BatchEnergy("A" * threshold, "cpu").steric_kernel == "sparse"
