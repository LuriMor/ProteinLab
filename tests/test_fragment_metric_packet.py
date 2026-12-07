"""Verify compact donor statistics and accounting in the ordinary fold path."""

import subprocess
import sys

import numpy as np
import pytest

from proteinlab.engine.backbone_cdl import CDL_SOURCE_SHA256, BackboneCDL
from proteinlab.engine.casp.anchor_fit import AnchorFitResult, project_backbone_anchors
from proteinlab.engine.casp.inputs import PreparedInput
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.search import CaspConfig, fold
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.native_output import read_native_backbone
from proteinlab.engine.structure import export_pdb
from proteinlab.research import fragment_bootstrap
from proteinlab.research.fragment_metric_packet import pack_fragment_metric, read_fragment_metric

SEQUENCE = "LSDEDFKA"


def fixture_arrays(sequence=SEQUENCE):
    size = len(sequence)
    edge = np.arange(size - 1)
    expected = np.zeros((size, size))
    weight = np.zeros_like(expected)
    support = np.zeros_like(expected, dtype=np.int64)
    expected[edge, edge + 1] = expected[edge + 1, edge] = 3.8
    weight[edge, edge + 1] = weight[edge + 1, edge] = 4.0
    expected[0, -1] = expected[-1, 0] = 8.21
    weight[0, -1] = weight[-1, 0] = 0.72
    support[0, -1] = support[-1, 0] = 19
    signs = np.linspace(-0.5, 0.5, size - 3)
    return expected, weight, support, signs


def test_fragment_packet_preserves_the_statistics_for_the_exact_sequence():
    arrays = fixture_arrays()
    payload = pack_fragment_metric(SEQUENCE, *arrays)
    decoded = read_fragment_metric(SEQUENCE, payload)
    for original, result in zip(
        arrays, (decoded.expected, decoded.weight, decoded.support, decoded.signs), strict=True
    ):
        np.testing.assert_array_equal(result, original)
        assert not result.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE flag"):
            result.setflags(write=True)
    assert len(payload) == 5 + 32 + 20 * 28 + 8 * 5
    for other, wrong in (("ASDEDFKA", payload), (SEQUENCE, payload + b"coordinates")):
        with pytest.raises(ValueError, match="size, version or query digest"):
            read_fragment_metric(other, wrong)


def test_fragment_packet_rejects_an_unsupported_nonlocal_restraint():
    expected, weight, support, signs = fixture_arrays()
    support[0, -1] = support[-1, 0] = 0
    with pytest.raises(ValueError, match="Unsupported pairs"):
        pack_fragment_metric(SEQUENCE, expected, weight, support, signs)


@pytest.mark.parametrize(
    ("cdl", "retry_requested", "charged"),
    [(None, False, 306), (BackboneCDL(CDL_SOURCE_SHA256, {}), False, 306), (None, True, 424)],
)
def test_fold_reserves_the_measured_fragment_budget_and_preserves_its_continuation(
    monkeypatch, cdl, retry_requested, charged
):
    metric = read_fragment_metric(SEQUENCE, pack_fragment_metric(SEQUENCE, *fixture_arrays()))
    builder = ParallelBackbone(SEQUENCE)
    model = builder.model(builder.extended)
    progress = []

    def bootstrap(packet, *, context, outlier_cdl, retry_plane_roll: bool):
        assert packet is metric
        assert outlier_cdl is cdl
        assert retry_plane_roll is retry_requested
        context.checkpoint()
        return fragment_bootstrap.FragmentBootstrap(model, charged, {"policy": "test"})

    monkeypatch.setattr(fragment_bootstrap, "bootstrap_prepared_fragment_metric", bootstrap)
    options = {
        "prepared": PreparedInput(SEQUENCE, (), {}),
        "config": CaspConfig(device="cpu", trajectories=8, refine=False),
        "seed": 164297,
        "coordinate_method": "prefix-cpu",
        "compact_pivots": True,
    }
    actual = fold(
        SEQUENCE,
        prepared_fragment_metric=metric,
        fragment_outlier_cdl=cdl,
        retry_fragment_plane_roll=retry_requested,
        budget=ExecutionBudget(max_evaluations=512, max_wall_ms=30_000),
        context=ExecutionContext(progress=progress.append),
        **options,
    )
    xyz = read_native_backbone(export_pdb(model, optimized=True).encode(), SEQUENCE)
    expected = fold(
        SEQUENCE,
        anchor_seed=project_backbone_anchors(SEQUENCE, xyz, tuple((i, i) for i in range(len(xyz)))),
        budget=ExecutionBudget(max_evaluations=512 - charged, max_wall_ms=30_000),
        **options,
    )

    assert actual.fragment_bootstrap_evaluations == charged
    assert actual.evaluations == actual.trace[-1].evaluations == progress[-1].evaluations == 512
    assert actual.statistics.anchor_fit_evaluations == expected.statistics.anchor_fit_evaluations
    assert actual.statistics.coarse_evaluations == expected.statistics.coarse_evaluations
    assert actual.provenance["fragment_bootstrap"]["packet_sha256"] == metric.packet_sha256
    assert [p.evaluations for p in progress] == sorted(p.evaluations for p in progress)
    assert [p.evaluations for p in progress if p.stage == "casp_fragment_bootstrap"] == [0, charged]
    for a, b in zip(actual.archive, expected.archive, strict=True):
        np.testing.assert_array_equal(a.model.coordinates, b.model.coordinates)


@pytest.mark.parametrize(("retry_requested", "budget_calls"), [(False, 341), (True, 400)])
def test_fold_rejects_a_packet_without_a_reserved_search_budget(retry_requested, budget_calls):
    metric = read_fragment_metric(SEQUENCE, pack_fragment_metric(SEQUENCE, *fixture_arrays()))
    with pytest.raises(ValueError, match="reserve fragment bootstrap and search"):
        fold(
            SEQUENCE,
            prepared_fragment_metric=metric,
            retry_fragment_plane_roll=retry_requested,
            budget=ExecutionBudget(max_evaluations=budget_calls, max_wall_ms=10_000),
            seed=164297,
        )


def test_fold_rejects_outlier_priority_without_a_packet():
    with pytest.raises(ValueError, match="requires a prepared fragment metric"):
        fold(
            SEQUENCE,
            fragment_outlier_cdl=BackboneCDL(CDL_SOURCE_SHA256, {}),
            budget=ExecutionBudget(max_evaluations=512, max_wall_ms=10_000),
            seed=164297,
        )


def test_packet_can_be_imported_before_the_solver():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from proteinlab.research.fragment_metric_packet import read_fragment_metric",
        ],
        check=True,
        capture_output=True,
    )


def test_fold_does_not_run_stock_search_if_the_fragment_anchor_fit_fails(monkeypatch):
    from proteinlab.engine.casp import search

    metric = read_fragment_metric(SEQUENCE, pack_fragment_metric(SEQUENCE, *fixture_arrays()))
    builder = ParallelBackbone(SEQUENCE)
    model = builder.model(builder.extended)
    monkeypatch.setattr(
        fragment_bootstrap,
        "bootstrap_prepared_fragment_metric",
        lambda *args, **kwargs: fragment_bootstrap.FragmentBootstrap(model, 306, {}),
    )
    monkeypatch.setattr(
        search,
        "fit_coordinate_anchors",
        lambda *args, **kwargs: AnchorFitResult(None, 1.0, None, 7, 0, "evaluation_budget"),
    )
    progress = []
    with pytest.raises(ValueError, match="eligible continuation anchor fit"):
        fold(
            SEQUENCE,
            prepared=PreparedInput(SEQUENCE, (), {}),
            config=CaspConfig(device="cpu", trajectories=8, refine=False),
            prepared_fragment_metric=metric,
            budget=ExecutionBudget(max_evaluations=512, max_wall_ms=30_000),
            seed=164297,
            context=ExecutionContext(progress=progress.append),
        )
    assert progress[-1].stage == "casp_anchor_fit"
    assert progress[-1].evaluations == 313
