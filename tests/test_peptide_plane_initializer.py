"""Geometry checks for the trans peptide-plane proposal."""

import numpy as np
import pytest

from proteinlab.engine.backbone_cdl import CDL_SOURCE_SHA256, GROUPS, BackboneCDL, CDLRow
from proteinlab.engine.casp.anchor_fit import CoordinateAnchors
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.steric import StericTopology
from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.ramachandran import (
    Category,
    ContourRegion,
    classify,
    contour_at,
    contour_outliers,
)
from proteinlab.research import fragment_bootstrap
from proteinlab.research.peptide_plane_initializer import (
    PeptidePlaneProjectionError,
    place_trans_peptide_planes,
)


def fixture():
    builder = ParallelBackbone("LSDEDFKA")
    canonical = builder.model(builder.extended)
    angles = np.tile(np.radians([-63.0, -42.0]), (len(canonical.sequence), 1))
    source = builder.model(angles).coordinates[:, 1].copy()
    source[3] += [0.07, -0.09, 0.04]
    topology = StericTopology.from_parameters(score_data().parameters, len(source))
    return source, canonical, topology


def bridge_lengths(backbone):
    return np.stack(
        (
            np.linalg.norm(backbone[:-1, 1] - backbone[:-1, 2], axis=1),
            np.linalg.norm(backbone[:-1, 2] - backbone[1:, 0], axis=1),
            np.linalg.norm(backbone[1:, 0] - backbone[1:, 1], axis=1),
            np.linalg.norm(backbone[:-1, 2] - backbone[:-1, 3], axis=1),
            np.linalg.norm(backbone[:-1, 3] - backbone[1:, 0], axis=1),
        )
    )


def test_plane_proposal_preserves_canonical_bridge_geometry():
    source, canonical, topology = fixture()
    proposal = place_trans_peptide_planes(source, canonical, topology)
    assert proposal.span_errors_angstrom[0] > 0.01
    assert proposal.span_errors_angstrom[-1] < 1e-8
    np.testing.assert_allclose(
        bridge_lengths(proposal.coordinates),
        bridge_lengths(canonical.coordinates),
        atol=1e-8,
        rtol=0,
    )
    first, second, _, hard_limits = topology.dense_arrays()
    flat = proposal.coordinates.reshape(-1, 3)
    overlaps = np.linalg.norm(flat[first] - flat[second], axis=1) < hard_limits
    assert proposal.hard_overlaps == int(overlaps.sum())
    assert proposal.pair_comparisons > 0


def test_outlier_priority_preserves_bridge_geometry():
    source, canonical, topology = fixture()
    measured = CDLRow("B", 50, (1.0,) * 12, (3.0,) * 12)
    cdl = BackboneCDL(CDL_SOURCE_SHA256, dict.fromkeys(GROUPS, (measured,)))
    default = place_trans_peptide_planes(source, canonical, topology)
    trial = place_trans_peptide_planes(source, canonical, topology, outlier_cdl=cdl)
    np.testing.assert_allclose(trial.coordinates[:, 1], default.coordinates[:, 1], atol=1e-12)
    np.testing.assert_allclose(
        bridge_lengths(trial.coordinates), bridge_lengths(canonical.coordinates), atol=1e-8
    )
    assert trial.pair_comparisons == default.pair_comparisons


def test_batched_contour_outliers_match_scalar_periodic_lookup():
    phi = np.deg2rad([-179.5, 180.0, 62.0, -57.0, -54.3, -123.4, 0.0, 803.8])
    psi = np.deg2rad([179.9, -180.0, 42.6, -47.9, 118.6, 130.3, 0.0, -947.1])
    for category in Category:
        expected = [
            classify(category, contour_at(category, a, b)) == ContourRegion.OUTLIER
            for a, b in zip(phi, psi, strict=True)
        ]
        np.testing.assert_array_equal(contour_outliers(category, phi, psi), expected)


def test_plane_proposal_is_equivariant_under_proper_rotation_and_translation():
    source, canonical, topology = fixture()
    c, s = np.cos(0.51), np.sin(0.51)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    translation = np.array([2, 3, -7])
    proposal = place_trans_peptide_planes(source, canonical, topology, phase_offset=0.5)
    moved = place_trans_peptide_planes(
        source @ rotation + translation, canonical, topology, phase_offset=0.5
    )
    np.testing.assert_allclose(
        moved.coordinates, proposal.coordinates @ rotation + translation, atol=1e-9, rtol=0
    )


def test_plane_proposal_rejects_coincident_calpha_sites():
    source, canonical, topology = fixture()
    source[2] = source[1]
    with pytest.raises(PeptidePlaneProjectionError, match="degenerate Cα trace") as failure:
        place_trans_peptide_planes(source, canonical, topology)
    assert len(failure.value.span_errors_angstrom) == 1


def test_bootstrap_charges_failed_plane_projection(monkeypatch):
    source, canonical, _ = fixture()

    def failed_projection(*args, **kwargs):
        raise PeptidePlaneProjectionError("Failed at the terminal frame", (0.40, 0.01, 0.0))

    monkeypatch.setattr(fragment_bootstrap, "place_trans_peptide_planes", failed_projection)
    result = fragment_bootstrap._bootstrap_peptide_planes(
        ParallelBackbone(canonical.sequence),
        canonical,
        CoordinateAnchors(tuple(range(len(source))), source),
        113,
        {},
        ExecutionContext(),
    )
    assert result.model is None
    assert result.evaluations == 116
    assert result.provenance["span_errors_angstrom"] == (0.40, 0.01, 0.0)
