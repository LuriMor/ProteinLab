"""Numerical and workflow regressions for source-anchored CASP reconstruction."""

import numpy as np
import pytest

from proteinlab.engine.casp.anchor_fit import (
    CoordinateAnchors,
    SeededAnchors,
    fit_coordinate_anchors,
    project_backbone_anchors,
)
from proteinlab.engine.casp.coordinates import BatchBackbone
from proteinlab.engine.casp.guidance import ANCHOR_GUIDE_POLICY
from proteinlab.engine.casp.inputs import PreparedInput
from proteinlab.engine.casp.search import CaspConfig, fold
from proteinlab.engine.casp.solver import (
    CASP_ANCHORED_VERSION,
    HYBRID_ID,
    CaspAnchoredConfig,
    installed_casp,
)
from proteinlab.engine.chemistry import residue
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext, RunSnapshot
from proteinlab.engine.geometry import BACKBONE_ATOMS, BACKBONE_ELEMENTS
from proteinlab.engine.reference_structure import (
    ReferenceAtom,
    ReferenceResidue,
    ReferenceStructure,
)
from proteinlab.engine.registry import INSTALLED_SOLVERS, run_solver
from proteinlab.engine.structure import validate_geometry

SEQUENCE = "GDELKASVMRQT"
BUDGET = ExecutionBudget(max_evaluations=64, max_wall_ms=30_000)


def _reference_xyz():
    builder = BatchBackbone(SEQUENCE)
    x = builder.extended.copy()
    x[1:-1] += np.linspace(-0.2, 0.1, len(x) - 2)[:, None]
    return builder.coordinates(x[None])[0][0]


def test_anchor_fit_respects_mask_rotations_and_clearance():
    xyz = _reference_xyz()
    mapping = tuple((i, i) for i in (1, 2, 3, 5, 6, 7, 8, 9))
    guide = project_backbone_anchors(SEQUENCE, xyz, mapping)
    seed = guide.angles.copy()
    seed[2:6, 1] += 0.08
    proper_rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    observations = guide.anchors.coordinates @ proper_rotation + [5.2, -9.1, 4.0]
    result = fit_coordinate_anchors(
        SEQUENCE, seed, CoordinateAnchors(guide.anchors.indices, observations), budget=BUDGET
    )
    assert 1 < result.evaluations <= BUDGET.max_evaluations
    assert result.best_clear_rmsd_angstrom < 0.12
    assert result.best_clear_rmsd_angstrom < result.initial_rmsd_angstrom
    assert np.asarray(result.angles).shape == (len(SEQUENCE), 2)
    assert validate_geometry(BatchBackbone(SEQUENCE).model(result.angles)).valid
    assert np.all(result.angles[[0, -1], [0, 1]] == 0)


def test_invalid_or_degenerate_anchor_mapping_is_rejected():
    xyz = _reference_xyz()
    seed = BatchBackbone(SEQUENCE).extended
    with pytest.raises(ValueError, match="correspondence"):
        project_backbone_anchors(SEQUENCE, xyz, ((1, 1), (3, 3), (4, 2)))
    with pytest.raises(ValueError, match="noncollinear"):
        fit_coordinate_anchors(
            SEQUENCE,
            seed,
            CoordinateAnchors((0, 1, 2), np.zeros((3, 3))),
            budget=BUDGET,
        )


def test_fold_charges_anchor_evaluations_to_total_and_preserves_selected_shape():
    xyz = _reference_xyz()
    mapping = tuple((i, i) for i in range(len(SEQUENCE)))
    guide = project_backbone_anchors(SEQUENCE, xyz, mapping)
    points = []
    result = fold(
        SEQUENCE,
        prepared=PreparedInput(SEQUENCE, (), {}),
        config=CaspConfig(device="cpu", trajectories=8, refine=False),
        budget=BUDGET,
        seed=991,
        anchor_seed=SeededAnchors(guide.angles, guide.anchors),
        context=ExecutionContext(progress=points.append),
        coordinate_method="prefix-cpu",
    )
    assert result.evaluations == BUDGET.max_evaluations
    assert result.statistics.anchor_fit_evaluations > 0
    assert result.evaluations == (
        result.statistics.anchor_fit_evaluations + result.statistics.coarse_evaluations
    )
    assert [p.evaluations for p in points] == sorted(p.evaluations for p in points)
    assert points[-1].evaluations == result.evaluations
    assert result.provenance["anchor_fit"]["selected_source_rmsd_angstrom"] < 0.12
    assert any(
        np.array_equal(item.model.coordinates, result.selected.coordinates)
        for item in result.archive
    )


def test_registered_hybrid_preserves_exact_source_identity_with_anchor_fit():
    xyz = _reference_xyz()
    names = [residue(code).component_id for code in SEQUENCE]
    reference = ReferenceStructure(
        "A",
        SEQUENCE,
        tuple(ReferenceResidue(i, name, i, "") for i, name in enumerate(names, 1)),
        tuple(
            ReferenceAtom(i, name, atom, element, tuple(map(float, xyz[i - 1, j])))
            for i, name in enumerate(names, 1)
            for j, (atom, element) in enumerate(zip(BACKBONE_ATOMS, BACKBONE_ELEMENTS, strict=True))
        ),
        (92.0,) * len(SEQUENCE),
        None,
        "test",
    )
    solver = installed_casp(HYBRID_ID, version=CASP_ANCHORED_VERSION)
    snapshot = RunSnapshot(
        sequence=SEQUENCE,
        algorithm_id=solver.algorithm_id,
        implementation_version=solver.implementation_version,
        parameter_schema_version=solver.parameter_schema_version,
        default_policy_version=solver.default_policy_version,
        parameters=CaspAnchoredConfig(
            device="cpu", trajectories=4, refine=False, fit_target_coordinates=True
        ).model_dump(mode="json"),
        seed=3,
        budget=BUDGET,
        representation=solver.default_representation,
        science=solver.science,
    )
    context = ExecutionContext(
        predicted_reference=lambda *_: (reference, {"reference_identity": "fixture"})
    )
    result = run_solver(INSTALLED_SOLVERS, snapshot, context)
    assert result.evaluations == BUDGET.max_evaluations
    assert result.metrics["anchor_fit_evaluations"].value > 0
    guidance = result.metrics["guidance"].value
    assert guidance["reference_identity"] == "fixture"
    assert guidance["mode"] == "ai_target_guided_reconstruction"
    assert guidance["anchor_policy"] == ANCHOR_GUIDE_POLICY
