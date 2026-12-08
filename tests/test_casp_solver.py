"""Verify the independent engine and its normal catalogue/worker/artifact path."""

import json
from math import pi, radians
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
from proteinlab.engine.atomic import _layout, load_rotamer_library
from proteinlab.engine.atomic_packing import _PackingEnergy, pack_atomic
from proteinlab.engine.casp.compact import COMPACT_PIVOT_POLICY, CompactPivots, radius_squared_delta
from proteinlab.engine.casp.coordinates import BatchBackbone
from proteinlab.engine.casp.guidance import target_distances
from proteinlab.engine.casp.inputs import PreparedInput
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.search import CaspConfig, fold
from proteinlab.engine.casp.solver import (
    CASP_ANCHORED_VERSION,
    CASP_AUTOMATIC_VERSION,
    CASP_BRIDGE_VERSION,
    CASP_COMPACT_VERSION,
    CASP_DISTANCE_RANK_VERSION,
    CASP_EMBEDDING_VERSION,
    CASP_GEOMETRY_VERSION,
    CASP_IDS,
    CASP_PARALLEL_VERSION,
    CASP_PREPARED_GUIDANCE_VERSION,
    CASP_REQUIRED_GUIDANCE_VERSION,
    CASP_VERSION,
    CLASSICAL_ID,
    HYBRID_ID,
    installed_casp,
)
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.geometry import Torsions, build_backbone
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


@pytest.mark.parametrize("length", [1, 4, 11, 46, 77, 106, 128])
def test_parallel_backbone_matches_sequential_with_odd_and_even_prefixes(length):
    sequence = (SEQUENCE * (1 + length // len(SEQUENCE)))[:length]
    generator = np.random.default_rng(length)
    angles = generator.uniform(-np.pi, np.pi, (5, length, 2))
    angles[0] = BatchBackbone(sequence).extended
    expected = BatchBackbone(sequence).coordinates(angles)
    actual = ParallelBackbone(sequence).coordinates(angles)
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(observed, reference, atol=1e-10, rtol=0)
    empty, _ = ParallelBackbone(sequence).coordinates(angles[:0])
    assert empty.shape == (0, length, 4, 3)


def test_cuda_prefix_geometry_and_energy_on_device():
    from proteinlab.engine.casp.energy import BatchEnergy

    sequence = (SEQUENCE * 7)[:128]
    try:
        scorer = BatchEnergy(sequence, "cuda")
    except RuntimeError as error:
        if BatchEnergy(sequence).device == "cpu":
            pytest.skip(str(error))
        raise

    xp = scorer._xp
    serial = BatchBackbone(sequence)
    parallel = ParallelBackbone(sequence, xp)
    angles = np.stack([serial.extended, serial.extended + 0.01])
    expected_xyz, expected_centers = serial.coordinates(angles)
    xyz, centers = parallel.coordinates(angles)
    assert isinstance(xyz, xp.ndarray)
    assert isinstance(centers, xp.ndarray)
    np.testing.assert_allclose(xp.asnumpy(xyz), expected_xyz, atol=1e-10, rtol=0)
    np.testing.assert_allclose(xp.asnumpy(centers), expected_centers, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        scorer.evaluate(xyz, centers, angles),
        scorer.evaluate(expected_xyz, expected_centers, angles),
        atol=2e-10,
        rtol=1e-11,
    )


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


def test_targeted_packing_keeps_the_final_trial_on_a_clear_backbone():
    builder = ParallelBackbone("AGTGAALVAGAT")
    backbone = builder.model(builder.extended)
    library = load_rotamer_library()
    options = {
        "budget": ExecutionBudget(max_evaluations=5, max_wall_ms=10_000),
        "residue_order": "clash_priority",
        "cache_pair_terms": True,
    }
    stock = pack_atomic(backbone, library, **options)
    targeted = pack_atomic(backbone, library, targeted_last_step=True, **options)

    assert targeted.evaluations == stock.evaluations == 5
    assert targeted.targeted_local_placements == targeted.targeted_evaluations == 0
    assert not targeted.targeted_accepted
    assert targeted.best_score == stock.best_score
    np.testing.assert_array_equal(targeted.best_model.coordinates, stock.best_model.coordinates)


def test_targeted_packing_charges_last_trial_and_keeps_incumbent_on_hard_rejection(monkeypatch):
    sequence = "WWYYW"
    backbone = build_backbone(
        sequence,
        Torsions(
            (None, *((radians(-60),) * 4)), (*((radians(-45),) * 4), None), (None, *([pi] * 4))
        ),
    )
    library = load_rotamer_library()
    options = {
        "budget": ExecutionBudget(max_evaluations=2, max_wall_ms=10_000),
        "residue_order": "clash_priority",
        "cache_pair_terms": True,
    }
    stock = pack_atomic(backbone, library, **options)
    assert stock.best_score.objective.total < stock.initial_score.objective.total
    index = 4
    span = _layout(sequence).spans[index]
    candidate = (index, stock.best_model.coordinates[span], stock.best_model.rotamers[index])
    monkeypatch.setattr(_PackingEnergy, "final_clash_candidate", lambda *_: (candidate, 2))
    checked = []

    def fail_clearance(energy, terms):
        checked.append(terms)
        return False

    monkeypatch.setattr(_PackingEnergy, "hard_clear", fail_clearance)
    result = pack_atomic(backbone, library, targeted_last_step=True, **options)

    assert len(checked) == result.targeted_evaluations == 1
    assert result.targeted_local_placements == result.evaluations == 2
    assert not result.targeted_accepted
    assert result.best_model is result.initial_model


def test_compact_pivot_matches_full_coordinate_rebuild_and_holds_proline_phi():
    rng = np.random.default_rng(8039)
    builder = ParallelBackbone(SEQUENCE)
    angles = rng.uniform(-np.pi, np.pi, (len(SEQUENCE), 2))
    xyz = builder.coordinates(angles[None])[0][0]
    sites = rng.integers(1, len(SEQUENCE) - 1, 120)
    axes = rng.integers(2, size=len(sites))
    rotation = rng.uniform(-np.pi, np.pi, len(sites))
    trials = np.broadcast_to(angles, (len(sites), *angles.shape)).copy()
    trials[np.arange(len(trials)), sites, axes] += rotation
    ca = builder.coordinates(trials)[0][:, :, 1]
    baseline = xyz[:, 1]
    radius = np.square(ca - ca.mean(axis=1, keepdims=True)).sum(axis=2).mean(axis=1)
    radius_start = np.square(baseline - baseline.mean(axis=0)).sum(axis=1).mean()
    np.testing.assert_allclose(
        radius_squared_delta(xyz, sites, axes, rotation), radius - radius_start, atol=1e-10, rtol=0
    )
    compact = CompactPivots(SEQUENCE, [(np.ones((3, 3)), np.linspace(-1, 1, 3))] * len(SEQUENCE))
    proposed = compact.propose(angles, xyz, rng)
    np.testing.assert_array_equal(
        proposed[[c == "P" for c in SEQUENCE], 0], angles[[c == "P" for c in SEQUENCE], 0]
    )
    np.testing.assert_array_equal(proposed[[0, -1]], angles[[0, -1]])
    assert np.count_nonzero(proposed != angles) == 1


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
    for migration, version in (("0013", CASP_VERSION), ("0014", CASP_PARALLEL_VERSION)):
        pins = json.loads((ROOT / f"migrations/data/casp-{migration}.json").read_text())
        for algorithm_id in CASP_IDS:
            spec = installed_casp(algorithm_id, version=version)
            assert pins[algorithm_id]["version"] == spec.implementation_version
            assert pins[algorithm_id]["specification"] == spec.manifest()
    hybrid = installed_casp(HYBRID_ID, version=CASP_ANCHORED_VERSION)
    pin = json.loads((ROOT / "migrations/data/casp-hybrid-0015.json").read_text())
    assert pin["version"] == hybrid.implementation_version
    assert pin["specification"] == hybrid.manifest()
    assert hybrid.parameter_model().fit_target_coordinates is False
    classical = installed_casp(CLASSICAL_ID, version=CASP_COMPACT_VERSION)
    pin = json.loads((ROOT / "migrations/data/casp-classical-0016.json").read_text())
    assert pin["version"] == classical.implementation_version
    assert pin["specification"] == classical.manifest()
    for migration, version in (
        ("0017", CASP_GEOMETRY_VERSION),
        ("0018", CASP_EMBEDDING_VERSION),
        ("0019", CASP_BRIDGE_VERSION),
        ("0020", CASP_DISTANCE_RANK_VERSION),
    ):
        geometry = installed_casp(HYBRID_ID, version=version)
        pin = json.loads((ROOT / f"migrations/data/casp-hybrid-{migration}.json").read_text())
        assert pin["version"] == geometry.implementation_version
        assert pin["specification"] == geometry.manifest()
        assert geometry.parameter_model().use_pair_geometry is False
        if version in (CASP_BRIDGE_VERSION, CASP_DISTANCE_RANK_VERSION):
            assert geometry.parameter_model().use_bridge_repair is False
        if version == CASP_DISTANCE_RANK_VERSION:
            assert geometry.parameter_model().use_distance_rank is False

    guided = installed_casp(HYBRID_ID, version=CASP_PREPARED_GUIDANCE_VERSION)
    pin = json.loads((ROOT / "migrations/data/casp-hybrid-0023.json").read_text())
    assert pin["version"] == guided.implementation_version
    assert pin["specification"] == guided.manifest()
    defaults = guided.parameter_model()
    assert defaults.trajectories == 8
    assert defaults.use_pair_geometry and defaults.use_distance_rank
    assert not defaults.fit_target_coordinates and not defaults.use_fragment_fusion
    required = installed_casp(HYBRID_ID, version=CASP_REQUIRED_GUIDANCE_VERSION)
    pin = json.loads((ROOT / "migrations/data/casp-hybrid-0025.json").read_text())
    assert pin["version"] == required.implementation_version
    assert pin["specification"] == required.manifest()
    automatic = installed_casp(HYBRID_ID, version=CASP_AUTOMATIC_VERSION)
    pin = json.loads((ROOT / "migrations/data/casp-hybrid-0026.json").read_text())
    assert pin["version"] == automatic.implementation_version
    assert pin["specification"] == automatic.manifest()



def test_casp_sequence_limit_is_independent_of_reference_and_standard_limits(app):
    with TestClient(app) as client:
        catalogue = {item["id"]: item for item in client.get("/v1/algorithms").json()["data"]}
        assert all(catalogue[key]["max_submission_sequence_length"] == 128 for key in CASP_IDS)
        assert catalogue["sa"]["max_submission_sequence_length"] == 64
        request = {
            "entry_id": str(uuid4()),
            "algorithm_id": "casp-classical",
            "new_entry": {"title": "Long CASP backbone", "sequence": (SEQUENCE * 7)[:128]},
            "seed": 918,
            "budget": {"max_evaluations": 16, "max_wall_ms": 30_000},
            "parameters": {"device": "cpu", "refine": False},
        }
        response = client.post("/v1/runs", json=request)
        assert response.status_code == 202, response.json()
        run = response.json()["data"]["run"]
        path = f"/v1/runs/{run['id']}"
        reference = client.get(path + "/reference").json()["data"]
        assert reference["status"] == "pending"
        worker = Worker(app.state.db, app.state.runs)
        claimed, snapshot = worker.claim()
        worker.execute(claimed, snapshot, Event(), lambda: None)
        assert client.get(path).json()["data"]["status"] == "completed"
        assert len(client.get(path + "/analysis").json()["data"]["residues"]) == 128

        too_long = {
            **request,
            "entry_id": str(uuid4()),
            "new_entry": {"title": "Oversized CASP", "sequence": (SEQUENCE * 7)[:129]},
        }
        assert client.post("/v1/runs", json=too_long).status_code == 422
        legacy = {
            **request,
            "entry_id": str(uuid4()),
            "algorithm_id": "sa",
            "parameters": {},
            "new_entry": {"title": "Oversized standard fold", "sequence": (SEQUENCE * 7)[:65]},
        }
        assert client.post("/v1/runs", json=legacy).json()["error"]["code"] == "solver_limit_exceeded"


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
            "parameters": {"device": "cpu", **({"use_pair_geometry": False, "use_distance_rank": False} if algorithm == HYBRID_ID else {})},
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
        expected_version = (
            CASP_AUTOMATIC_VERSION if algorithm == HYBRID_ID else CASP_COMPACT_VERSION
        )
        assert run["snapshot"]["implementation_version"] == expected_version
        if algorithm == HYBRID_ID:
            controls = run["snapshot"]["parameters"]
            assert controls["trajectories"] == 8
            assert not controls["use_pair_geometry"] and not controls["use_distance_rank"]
            assert not controls["fit_target_coordinates"] and not controls["use_fragment_fusion"]
        assert run["evaluations"] <= 128
        if algorithm == "casp-hybrid":
            assert run["result"]["metrics"]["guidance"]["value"]["mode"] == "classical_fallback"
        summary = next(item for item in run["result"]["artifacts"] if item["format"] == "json")
        details = client.get(path + "/artifacts/" + summary["id"]).json()
        if algorithm == CLASSICAL_ID:
            assert details["provenance"]["local_move"]["method"] == COMPACT_PIVOT_POLICY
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


def test_requested_fragment_fusion_fails_without_a_verified_packet(app, tmp_path, monkeypatch):
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(tmp_path / "no-packet.json"))
    with TestClient(app) as client:
        response = client.post(
            "/v1/runs",
            json={
                "algorithm_id": HYBRID_ID,
                "entry_id": str(uuid4()),
                "new_entry": {"title": "Missing fusion", "sequence": "AAAAGAAA"},
                "parameters": {"device": "cpu", "use_fragment_fusion": True},
            },
        )
        assert response.status_code == 202, response.json()
        run_id = response.json()["data"]["run"]["id"]
        worker = Worker(app.state.db, app.state.runs)
        claimed, snapshot = worker.claim()
        assert str(claimed) == run_id
        worker.execute(claimed, snapshot, Event(), lambda: None)
        run = client.get(f"/v1/runs/{run_id}").json()["data"]
        assert run["status"] == "failed"
        assert run["failure_code"] == "fragment_fusion_unavailable"
        assert run["result"] is None


def test_guided_catalogue_rollback_preserves_saved_v9_and_v8_defaults(app):
    config = Config(str(ROOT / "alembic.ini"))
    request = {
        "entry_id": str(uuid4()),
        "algorithm_id": HYBRID_ID,
        "new_entry": {"title": "Version preservation", "sequence": "AAAAGAAA"},
        "seed": 918,
        "budget": {"max_evaluations": 16, "max_wall_ms": 30_000},
    }
    with TestClient(app) as client:
        saved = client.post("/v1/runs", json=request).json()["data"]["run"]
        assert saved["snapshot"]["implementation_version"] == CASP_AUTOMATIC_VERSION
        with app.state.db.connect() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, "0023_expand_sequence_limits")
        assert client.get(f"/v1/runs/{saved['id']}").json()["data"]["snapshot"] == saved["snapshot"]
        catalogue = next(x for x in client.get("/v1/algorithms").json()["data"] if x["id"] == HYBRID_ID)
        assert [v["version"] for v in catalogue["versions"] if v["enabled"]] == [CASP_DISTANCE_RANK_VERSION]
        with app.state.db.connect() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        assert client.get(f"/v1/runs/{saved['id']}").json()["data"]["snapshot"] == saved["snapshot"]
        catalogue = next(x for x in client.get("/v1/algorithms").json()["data"] if x["id"] == HYBRID_ID)
        assert [v["version"] for v in catalogue["versions"] if v["enabled"]] == [CASP_AUTOMATIC_VERSION]
        old = installed_casp(HYBRID_ID, version=CASP_DISTANCE_RANK_VERSION).parameter_model()
        assert old.trajectories == 16 and not old.use_pair_geometry and not old.use_distance_rank


@pytest.mark.parametrize("legacy", [False, True])
def test_hybrid_missing_guidance_uses_versioned_recovery(app, tmp_path, monkeypatch, legacy):
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(tmp_path / "absent.json"))
    monkeypatch.setenv("PROTEINLAB_CASP_TRROSETTA_MODEL", str(tmp_path / "absent-model"))
    with TestClient(app) as client:
        if legacy:
            config = Config(str(ROOT / "alembic.ini"))
            with app.state.db.connect() as connection:
                config.attributes["connection"] = connection
                command.downgrade(config, "0025_require_hybrid_guidance")
        response = client.post("/v1/runs", json={
            "entry_id": str(uuid4()), "algorithm_id": HYBRID_ID,
            "new_entry": {"title": "Missing learned guidance", "sequence": "YYDPETGTWY"},
            "seed": 918,
            "budget": {"max_evaluations": 128, "max_wall_ms": 20_000},
        })
        saved = response.json()["data"]["run"]
        expected = CASP_REQUIRED_GUIDANCE_VERSION if legacy else CASP_AUTOMATIC_VERSION
        assert saved["snapshot"]["implementation_version"] == expected
        assert saved["snapshot"]["parameters"]["use_pair_geometry"]
        assert saved["snapshot"]["parameters"]["use_distance_rank"]
        worker = Worker(app.state.db, app.state.runs)
        claimed, snapshot = worker.claim()
        worker.execute(claimed, snapshot, Event(), lambda: None)
        run = client.get(f"/v1/runs/{saved['id']}").json()["data"]
        if legacy:
            assert run["status"] == "failed"
            assert run["failure_code"] == "hybrid_guidance_unavailable"
            assert run["result"] is None
        else:
            assert run["status"] == "completed"
            assert run["result"]["metrics"]["guidance"]["value"]["mode"] == "classical_fallback"
            assert run["progress"]["stage"] == "casp_validate_structure"
            analysis = client.get(f"/v1/runs/{saved['id']}/analysis").json()["data"]
            assert analysis["validation"]["valid"]


def test_automatic_hybrid_recovers_from_interrupted_search(app, tmp_path, monkeypatch):
    from hashlib import sha256

    from proteinlab.engine import scientific_storage
    from proteinlab.engine.casp import guidance_inputs

    sequence = "GAKDQFKDVADKFGPQQKA"
    root = tmp_path / "scientific"
    cache = root / ".local/casp-automatic-v1" / sha256(sequence.encode()).hexdigest()
    cache.mkdir(parents=True)
    (cache / "geometry.json").write_text("interrupted cache write")
    (cache / "alignment.json").write_text("interrupted cache write")
    executable = tmp_path / "slow-search"
    executable.write_text("#!/bin/sh\nexec /bin/sleep 60\n")
    executable.chmod(0o700)
    monkeypatch.setattr(scientific_storage, "STORAGE_OVERRIDE", str(root))
    monkeypatch.setattr(scientific_storage, "SCIENTIFIC_MOUNT", root)
    monkeypatch.setattr(guidance_inputs, "SCIENTIFIC_MOUNT", root)
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(tmp_path / "absent.json"))
    monkeypatch.setenv("PROTEINLAB_CASP_BLASTP", str(executable))
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE", str(root / "search"))
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE", "interrupted-search-test")
    with TestClient(app) as client:
        request = {
            "entry_id": str(uuid4()),
            "algorithm_id": HYBRID_ID,
            "new_entry": {"title": "Interrupted search", "sequence": sequence},
            "seed": 918,
            "budget": {"max_evaluations": 128, "max_wall_ms": 20_000},
        }
        response = client.post("/v1/runs", json=request)
        assert response.status_code == 202
        worker = Worker(app.state.db, app.state.runs)
        run_id, snapshot = worker.claim()
        worker.execute(run_id, snapshot, Event(), lambda: None)
        saved = client.get(f"/v1/runs/{run_id}").json()["data"]
        assert saved["status"] == "completed"
        metrics = saved["result"]["metrics"]
        assert metrics["guidance"]["value"]["mode"] == "classical_fallback"
        geometry = metrics["guidance_inputs"]["value"]["geometry"]
        assert geometry["alignment_search"]["status"] == "search-timeout"
        validation = client.get(f"/v1/runs/{run_id}/analysis").json()["data"]["validation"]
        assert validation["valid"]
        assert not list(cache.glob("prepare-*"))
        retry_request = {key: value for key, value in request.items() if key != "new_entry"}
        retry = client.post("/v1/runs", json=retry_request).json()["data"]
        assert retry["disposition"] == "created"
        assert retry["run"]["id"] != saved["id"]


def test_completed_hybrid_is_reused_only_for_current_guidance_release(app, monkeypatch):
    monkeypatch.setenv("PROTEINLAB_CASP_DRIVE_INDEX_SHA256", "a" * 64)
    with TestClient(app) as client:
        entry_id = str(uuid4())
        request = {
            "entry_id": entry_id,
            "algorithm_id": HYBRID_ID,
            "seed": 718,
            "budget": {"max_evaluations": 128, "max_wall_ms": 20000},
        }
        submission = client.post("/v1/runs", json={
            **request, "new_entry": {"title": "Resource revision control", "sequence": "GAAAGAAA"},
        })
        assert submission.status_code == 202, submission.text
        worker = Worker(app.state.db, app.state.runs)
        run_id, snapshot = worker.claim()
        worker.execute(run_id, snapshot, Event(), lambda: None)
        done = client.get(f"/v1/runs/{run_id}").json()["data"]
        assert done["status"] == "completed"
        same = client.post("/v1/runs", json=request).json()["data"]
        assert same["disposition"] == "reused"
        monkeypatch.setenv("PROTEINLAB_CASP_DRIVE_INDEX_SHA256", "b" * 64)
        newer = client.post("/v1/runs", json=request).json()["data"]
        assert newer["disposition"] in {"created", "requeued"}
        assert newer["run"]["status"] == "queued"


def test_same_drive_release_retries_fallback_after_index_outage(app, tmp_path, monkeypatch):
    from proteinlab.backend.models import RunResult
    from proteinlab.engine import scientific_storage
    from proteinlab.engine.casp import guidance_inputs
    from proteinlab.engine.casp.pair_geometry_cache import INDEX_SCHEMA

    index = tmp_path / "index.json"
    executable = tmp_path / "empty-search"
    executable.write_text(
        '#!/bin/sh\nwhile [ "$1" != "-out" ]; do shift; done\n: > "$2"\n'
    )
    executable.chmod(0o700)
    monkeypatch.setattr(scientific_storage, "STORAGE_OVERRIDE", str(tmp_path))
    monkeypatch.setattr(scientific_storage, "SCIENTIFIC_MOUNT", tmp_path)
    monkeypatch.setattr(scientific_storage, "SCIENTIFIC_READ_ROOT", None)
    monkeypatch.setattr(guidance_inputs, "SCIENTIFIC_MOUNT", tmp_path)
    monkeypatch.delenv("PROTEINLAB_CASP_PAIR_GEOMETRY_ROOT", raising=False)
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(index))
    monkeypatch.setenv("PROTEINLAB_CASP_DRIVE_INDEX_SHA256", "c" * 64)
    monkeypatch.setenv("PROTEINLAB_CASP_BLASTP", str(executable))
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE", str(tmp_path / "search"))
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE", "index-outage-test")
    with TestClient(app) as client:
        request = {
            "entry_id": str(uuid4()), "algorithm_id": HYBRID_ID, "seed": 718,
            "budget": {"max_evaluations": 128, "max_wall_ms": 20_000},
        }
        submission = client.post("/v1/runs", json={
            **request, "new_entry": {"title": "Drive index outage", "sequence": "YYDPETGTWY"},
        })
        assert submission.status_code == 202, submission.text
        worker = Worker(app.state.db, app.state.runs)
        for retryable in (True, False):
            run_id, snapshot = worker.claim()
            worker.execute(run_id, snapshot, Event(), lambda: None)
            route = f"/v1/runs/{run_id}"
            saved = client.get(route).json()["data"]
            assert saved["status"] == "completed"
            geometry = saved["result"]["metrics"]["guidance_inputs"]["value"]["geometry"]
            assert geometry["alignment_search"]["status"] == "no-eligible-homologs"
            assert geometry["retryable"] is retryable
            assert client.get(route + "/analysis").json()["data"]["validation"]["valid"]
            if retryable:
                with app.state.runs.sessions.begin() as session:
                    old_result = session.get(RunResult, run_id)
                    old_metrics = saved["result"]["metrics"]
                    old_metrics["guidance_inputs"]["value"]["geometry"]["retryable"] = False
                    old_result.metrics = old_metrics
                index.write_text(json.dumps({"schema": INDEX_SCHEMA, "records": {}}))
            repeat = client.post("/v1/runs", json=request).json()["data"]
            if retryable:
                assert repeat["disposition"] in {"created", "requeued"}
                assert repeat["run"]["status"] == "queued"
            else:
                assert repeat["disposition"] == "reused"
