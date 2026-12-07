from time import monotonic

import numpy as np
import pytest

from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.contracts import ExecutionContext
from proteinlab.research.continuous_plane_roll import ROLL_CALLS, _RollSystem, roll_peptide_planes

SEQUENCE = "AGTQVIAK"


@pytest.fixture
def distorted_proposal():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    backbone = ParallelBackbone(SEQUENCE)
    angles = np.tile([[-1.1, -0.75]], (len(SEQUENCE), 1))
    xyz = backbone.coordinates(angles[None])[0][0]
    proposal = xyz.copy()
    distortion = np.linspace(-0.35, 0.55, len(SEQUENCE) - 1)
    for i, angle in enumerate(distortion):
        start, end = xyz[i : i + 2, 1]
        axis = end - start
        proper_roll = rotation.from_rotvec(angle * axis / np.linalg.norm(axis))
        atoms = np.stack((xyz[i + 1, 0], xyz[i, 2], xyz[i, 3]))
        proposal[i + 1, 0], proposal[i, 2], proposal[i, 3] = (
            proper_roll.apply(atoms - start) + start
        )
    return proposal, distortion


def test_plane_roll_sparse_jacobian_matches_central_differences(distorted_proposal):
    proposal, distortion = distorted_proposal
    system = _RollSystem(SEQUENCE, proposal)
    rolls = distortion / 3

    def evaluate(angles):
        return system.residual_matrix(*system.rotated(angles))

    _, jacobian = evaluate(rolls)
    step = 1e-6
    basis = np.eye(len(rolls))
    finite_diff = np.column_stack(
        [
            (evaluate(rolls + step * direction)[0] - evaluate(rolls - step * direction)[0])
            / (2 * step)
            for direction in basis
        ]
    )
    assert jacobian.nnz == 2 * (len(SEQUENCE) - 2)
    np.testing.assert_allclose(jacobian.toarray(), finite_diff, atol=2e-9, rtol=1e-7)


def test_plane_roll_reduces_bend_error_and_preserves_fixed_ca_bridges(distorted_proposal):
    proposal, _ = distorted_proposal
    original = proposal.copy()
    fit = roll_peptide_planes(
        SEQUENCE, proposal, context=ExecutionContext(), deadline=monotonic() + 30
    )
    output = fit.coordinates
    assert output is not None
    assert 0 < fit.evaluations <= ROLL_CALLS
    assert fit.rms_bend_before_deg > 1.0
    assert fit.rms_bend_after_deg < 0.1 * fit.rms_bend_before_deg
    np.testing.assert_array_equal(proposal, original)
    np.testing.assert_array_equal(output[:, 1], proposal[:, 1])
    np.testing.assert_array_equal(output[0, 0], proposal[0, 0])
    np.testing.assert_array_equal(output[-1, 2:], proposal[-1, 2:])

    def bridge_distances(xyz):
        atoms = np.stack((xyz[:-1, 1], xyz[:-1, 2], xyz[:-1, 3], xyz[1:, 0], xyz[1:, 1]), axis=1)
        return np.linalg.norm(atoms[:, :, None] - atoms[:, None, :], axis=-1)

    np.testing.assert_allclose(
        bridge_distances(output), bridge_distances(proposal), atol=1e-12, rtol=0
    )


def test_plane_roll_counts_new_jacobian_configurations_against_cap(distorted_proposal, monkeypatch):
    proposal, distortion = distorted_proposal
    optimize = pytest.importorskip("scipy.optimize")

    def probe_jacobian(fun, start, *, jac, **_):
        fun(start)
        jac(start)
        fun(-distortion)
        jac(-distortion)
        for offset in range(1, ROLL_CALLS + 1):
            jac(start + offset * 0.01)
        pytest.fail("Distinct Jacobian probes bypassed the roll evaluation cap")

    monkeypatch.setattr(optimize, "least_squares", probe_jacobian)
    fit = roll_peptide_planes(
        SEQUENCE, proposal, context=ExecutionContext(), deadline=monotonic() + 30
    )
    assert fit.termination == "evaluation_budget"
    assert fit.evaluations == ROLL_CALLS
    assert fit.coordinates is not None
    assert fit.rms_bend_after_deg < 1e-5
