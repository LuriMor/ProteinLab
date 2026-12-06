"""Verify the independent engine and its normal catalogue/worker/artifact path."""

import json
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from proteinlab.backend.app import ROOT, create_app
from proteinlab.backend.artifacts import ArtifactStore
from proteinlab.backend.config import Settings
from proteinlab.backend.database import make_engine
from proteinlab.backend.worker import Worker
from proteinlab.engine.casp.coordinates import BatchBackbone
from proteinlab.engine.casp.guidance import target_distances
from proteinlab.engine.casp.inputs import PreparedInput
from proteinlab.engine.casp.search import CaspConfig, fold
from proteinlab.engine.casp.solver import CASP_IDS, installed_casp
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.reference_structure import (
    ReferenceAtom,
    ReferenceResidue,
    ReferenceStructure,
)
from proteinlab.engine.structure import validate_geometry

SEQUENCE = "NLYIQWLKDGGPSSGRPPPS"


def test_batched_backbone_matches_scalar_geometry_and_centers():
    chain = BatchBackbone(SEQUENCE)
    generator = np.random.default_rng(14)
    angles = generator.uniform(-np.pi, np.pi, (5, len(SEQUENCE), 2))
    xyz, centers = chain.coordinates(angles)
    for batch, torsions in enumerate(angles):
        model = chain.model(torsions)
        np.testing.assert_allclose(xyz[batch], model.coordinates, atol=1e-11, rtol=0)
        scalar_centers = [
            model.coordinates[i, 1] if center is None else center
            for i, center in enumerate(model.sidechain_centers)
        ]
        np.testing.assert_allclose(centers[batch], scalar_centers, atol=1e-11, rtol=0)


def test_seeded_search_budget_progress_archive_and_chemistry():
    points = []
    options = {
        "prepared": PreparedInput(SEQUENCE, (), {}),
        "config": CaspConfig(device="cpu", trajectories=8, refine=False),
        "budget": ExecutionBudget(max_evaluations=97, max_wall_ms=30_000),
        "seed": 91,
    }
    result = fold(SEQUENCE, context=ExecutionContext(progress=points.append), **options)
    repeat = fold(SEQUENCE, **options)
    assert result.evaluations == points[-1].evaluations == 97
    assert sorted(point.evaluations for point in points) == [point.evaluations for point in points]
    assert result.statistics.proposals == 89
    assert sum(result.statistics.move_attempts.values()) == result.statistics.proposals
    assert sum(result.statistics.move_accepts.values()) == result.statistics.accepted
    assert result.minimum_objective <= result.selected_objective.total
    assert len(result.archive) == result.statistics.retained_candidates <= 24
    assert validate_geometry(result.selected).valid
    assert all(validate_geometry(item.model).valid for item in result.archive)
    np.testing.assert_array_equal(result.selected.coordinates, repeat.selected.coordinates)


def test_target_guidance_requires_exact_sequence_and_pair_eligibility():
    sequence = "AAAAAAAA"
    reference = ReferenceStructure(
        "A",
        sequence,
        tuple(ReferenceResidue(i, "ALA", i, "") for i in range(1, 9)),
        tuple(ReferenceAtom(i, "ALA", "CA", "C", (float(i), 0.0, 0.0)) for i in range(1, 9)),
        (80.0, 10.0, *([80.0] * 6)),
        None,
        "test-fixture",
    )
    pairs = target_distances(sequence, reference)
    assert {(pair.i, pair.j) for pair in pairs} == {(0, 6), (0, 7)}
    with pytest.raises(ValueError, match="exact query"):
        target_distances("CCCCCCCC", reference)


@pytest.fixture
def app(tmp_path: Path):
    base = make_engine(Settings())
    schema = f"casp_test_{uuid4().hex}"
    with base.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_engine(
        base.url.update_query_dict({"options": f"-csearch_path={schema}"}), hide_parameters=True
    )
    config = Config(str(ROOT / "alembic.ini"))
    try:
        with engine.connect() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield create_app(engine=engine, artifacts=ArtifactStore(tmp_path / "artifacts"))
    finally:
        engine.dispose()
        with base.begin() as connection:
            connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        base.dispose()


def test_migration_manifest_matches_installed_solver():
    pins = json.loads((ROOT / "migrations/data/casp-0013.json").read_text())
    for algorithm_id in CASP_IDS:
        spec = installed_casp(algorithm_id)
        assert pins[algorithm_id]["version"] == spec.implementation_version
        assert pins[algorithm_id]["specification"] == spec.manifest()


@pytest.mark.parametrize("algorithm", CASP_IDS)
def test_api_worker_saved_fold_optimizer_and_refinement(app, algorithm):
    with TestClient(app) as client:
        catalogue = {item["id"]: item for item in client.get("/v1/algorithms").json()["data"]}
        assert all(catalogue[key]["available"] for key in CASP_IDS)
        request = {
            "algorithm_id": algorithm,
            "entry_id": str(uuid4()),
            "new_entry": {"title": "CASP end to end", "sequence": "AAAAGAAA"},
            "seed": 918,
            "budget": {"max_evaluations": 128, "max_wall_ms": 20_000},
            "parameters": {"device": "cpu", "trajectories": 8},
        }
        response = client.post("/v1/runs", json=request)
        assert response.status_code == 202, response.json()
        run_id = response.json()["data"]["run"]["id"]
        worker = Worker(app.state.db, app.state.runs)
        claimed, snapshot = worker.claim()
        assert str(claimed) == run_id
        stopping = Event()
        # Seed the existing queue's terminal state for a deterministic offline fallback.
        with worker.runs.sessions.begin() as session:
            session.execute(
                text(
                    "UPDATE reference_predictions SET status='unavailable',"
                    " failure_code='provider_unavailable' WHERE sequence=:sequence"
                ),
                {"sequence": snapshot.sequence},
            )
        worker.execute(claimed, snapshot, stopping, lambda: None)
        path = f"/v1/runs/{run_id}"
        run = client.get(path).json()["data"]
        assert run["status"] == "completed", run
        assert run["evaluations"] <= 128
        if algorithm == "casp-hybrid":
            assert run["result"]["metrics"]["guidance"]["value"]["mode"] == "classical_fallback"
        analysis = client.get(path + "/analysis").json()["data"]
        assert analysis["validation"]["valid"]
        assert (
            analysis["trace"][-1]["evaluations"]
            == run["result"]["metrics"]["coarse_evaluations"]["value"]
        )
        assert run["result"]["metrics"]["refinement_status"]["value"] == "refined"
        heavy = client.get(path + "/analysis?stage=refined")
        assert heavy.status_code == 200, heavy.json()
        assert heavy.json()["data"]["representation"] == "heavy_atom"
        assert heavy.json()["data"]["atomic_bonds"]
        report = client.get(path + "/report")
        assert report.status_code == 200 and report.content.startswith(b"%PDF")
        repeated = client.post("/v1/runs", json=request)
        assert repeated.status_code == 200 and repeated.json()["data"]["run"]["id"] == run_id
