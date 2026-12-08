import json
import subprocess
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from proteinlab.engine.casp import pair_geometry_cache
from proteinlab.engine.casp.anchor_fit import CoordinateAnchors, _AnchorFit
from proteinlab.engine.casp.broad_rank import BROAD_DISTANCE_RANK_POLICY, prepare_rank
from proteinlab.engine.casp.cartesian_clearance import _wca
from proteinlab.engine.casp.energy import BatchEnergy
from proteinlab.engine.casp.inputs import PreparedInput
from proteinlab.engine.casp.pair_embedding import trans_bridge_shape
from proteinlab.engine.casp.pair_geometry import (
    OUTPUT_BINS,
    TRROSETTA_MODEL_SHA256,
    read_pair_geometry,
)
from proteinlab.engine.casp.pair_relax import TorsionRelax
from proteinlab.engine.casp.pair_seed import PAIR_SEED_CAP
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.search import CaspConfig, _Archive, fold
from proteinlab.engine.casp.soft_clearance import _linearize
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.structure import validate_geometry

SEQUENCE = "AGTGAALVAGAT"


def test_cartesian_clearance_wca_derivative_matches_finite_difference():
    distances = np.array([1.9, 2.8, 3.1, 4.7])
    contacts = np.array([3.3, 3.1, 3.1, 3.4])
    direction = np.array([0.3, -0.8, 0.2, 0.1])
    step = 1e-6
    _, gradient = _wca(distances, contacts)
    plus, _ = _wca(distances + step * direction, contacts)
    minus, _ = _wca(distances - step * direction, contacts)
    np.testing.assert_allclose(gradient @ direction, (plus - minus) / (2 * step), rtol=2e-6)
    np.testing.assert_array_equal(gradient[2:], 0.0)


def test_anchor_selection_enforces_projection_repair_wca_ceiling():
    builder = ParallelBackbone(SEQUENCE)
    initial = builder.extended.copy()
    alternate = initial.copy()
    alternate[4, 1] += 0.3
    coordinates = builder.coordinates(np.stack([initial, alternate]))[0][:, :, 1]
    anchors = CoordinateAnchors(tuple(range(len(SEQUENCE))), coordinates[0])
    archive = _Archive(len(SEQUENCE), anchors, anchor_wca_ceiling=5.0)
    archive.offer(initial, np.array([6, 0, 0, 0, 0, 0]), coordinates[0], 0)
    archive.offer(alternate, np.array([4, 0, 0, 0, 0, 0]), coordinates[1], 1)
    np.testing.assert_array_equal(archive.select().angles, alternate)


def test_trans_bridge_preserves_calpha_and_recovers_ideal_junction_lengths():
    builder = ParallelBackbone(SEQUENCE)
    canonical = builder.coordinates(builder.extended[None])[0][0]
    rotation = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    local = canonical @ rotation + [5, 7, -8]
    local[1:, 0, 1] += 0.7
    local[:-1, 2, 2] += 0.4
    restored = trans_bridge_shape(local, canonical)
    np.testing.assert_array_equal(restored[:, 1], local[:, 1])
    np.testing.assert_allclose(
        np.linalg.norm(restored[1:, 0] - restored[:-1, 2], axis=1),
        np.linalg.norm(canonical[1:, 0] - canonical[:-1, 2], axis=1),
        atol=1e-12,
        rtol=0,
    )


def _packet(*, polar_support=True, **extra):
    rng = np.random.default_rng(8039)
    n = len(SEQUENCE)
    data = {name: rng.uniform(0.01, 1, (n, n, bins)) for name, bins in OUTPUT_BINS.items()}
    data["dist"][..., 1:21] *= 4
    if not polar_support:
        data["phi"].fill(0)
        data["phi"][..., 0] = 1
    for values in data.values():
        values /= values.sum(axis=-1, keepdims=True)
    stream = BytesIO()
    np.savez_compressed(stream, **data, **extra)
    return stream.getvalue()


def test_geometry_score_is_rigid_invariant_and_search_respects_budget():
    guide = read_pair_geometry(SEQUENCE, _packet())
    builder = ParallelBackbone(SEQUENCE)
    xyz = builder.coordinates(builder.extended[None])[0]
    score = guide.compile()
    rotation = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    np.testing.assert_allclose(score(xyz), score(xyz @ rotation + [8, 22, -3]), atol=1e-10, rtol=0)
    assert np.isfinite(score(xyz)).all() and not np.allclose(score(xyz), 0.0)
    points = []
    result = fold(
        SEQUENCE,
        prepared=PreparedInput(SEQUENCE, (), {}),
        pair_geometry=guide,
        embed_pair_geometry=True,
        compact_pivots=True,
        coordinate_method="prefix-cpu",
        seed=8,
        config=CaspConfig(trajectories=4, refine=False, device="cpu"),
        budget=ExecutionBudget(max_evaluations=43, max_wall_ms=30000),
        context=ExecutionContext(progress=points.append),
    )
    assert result.evaluations == points[-1].evaluations == 43
    assert result.statistics.pair_seed_evaluations == 0
    assert result.provenance["pair_seed"]["status"] == "insufficient_budget"
    assert validate_geometry(result.selected).valid
    assert np.isfinite(result.selected_objective.raw_components["restraint"])


def test_broad_distances_select_from_the_same_retained_archive():
    guide = read_pair_geometry(SEQUENCE, _packet())
    options = {
        "prepared": PreparedInput(SEQUENCE, (), {}),
        "pair_geometry": guide,
        "embed_pair_geometry": True,
        "compact_pivots": True,
        "coordinate_method": "prefix-cpu",
        "seed": 8,
        "config": CaspConfig(trajectories=4, refine=False, device="cpu"),
        "budget": ExecutionBudget(max_evaluations=120, max_wall_ms=30_000),
    }
    stock = fold(SEQUENCE, **options)
    ranked = fold(SEQUENCE, **options, rank_broad_distances=True)
    assert stock.evaluations == ranked.evaluations == 120
    np.testing.assert_array_equal(
        [row.model.coordinates for row in stock.archive],
        [row.model.coordinates for row in ranked.archive],
    )
    candidates = [stock.selected, *(row.model for row in stock.archive)]
    rank = prepare_rank(guide)
    assert rank is not None
    scores = rank.score(np.stack([model.coordinates for model in candidates]))
    np.testing.assert_array_equal(
        ranked.selected.coordinates, candidates[np.argmin(scores)].coordinates
    )
    assert ranked.provenance["archive_selection"]["policy"] == BROAD_DISTANCE_RANK_POLICY
    assert "archive_selection" not in stock.provenance


def test_pair_bootstrap_falls_back_and_charges_for_unusable_frames():
    guide = read_pair_geometry(SEQUENCE, _packet(polar_support=False))
    points = []
    result = fold(
        SEQUENCE,
        prepared=PreparedInput(SEQUENCE, (), {}),
        pair_geometry=guide,
        embed_pair_geometry=True,
        coordinate_method="prefix-cpu",
        seed=8,
        config=CaspConfig(trajectories=4, refine=False, device="cpu"),
        budget=ExecutionBudget(max_evaluations=2 * PAIR_SEED_CAP, max_wall_ms=30000),
        context=ExecutionContext(progress=points.append),
    )
    details = result.provenance["pair_seed"]
    assert details["status"] == "unusable_frames" and details["starts"] == 0
    assert details["stress_final"] <= details["stress_initial"]
    assert 0 < result.statistics.pair_seed_evaluations < PAIR_SEED_CAP
    assert result.evaluations == result.trace[-1].evaluations == points[-1].evaluations
    assert result.evaluations == 2 * PAIR_SEED_CAP
    assert validate_geometry(result.selected).valid


def test_cleanup_torsion_torques_match_directional_finite_differences():
    relaxer = TorsionRelax(read_pair_geometry(SEQUENCE, _packet()))
    rng = np.random.default_rng(147)
    angles = relaxer.builder.extended + rng.normal(0, 0.17, (len(SEQUENCE), 2))
    analytic = relaxer.evaluate(angles).gradient
    for direction in rng.normal(size=(3, len(analytic))):
        perturbation = np.zeros_like(angles)
        perturbation[relaxer.r, relaxer.a] = 1e-6 * direction
        forward = relaxer.evaluate(angles + perturbation).loss
        backward = relaxer.evaluate(angles - perturbation).loss
        np.testing.assert_allclose(analytic @ direction, (forward - backward) / 2e-6, rtol=2e-5)


def test_soft_clearance_reuses_the_geometry_validated_by_anchor_fit(monkeypatch):
    guide = read_pair_geometry(SEQUENCE, _packet())
    builder = ParallelBackbone(SEQUENCE)
    angles = builder.extended
    coordinates, centers = builder.coordinates(angles[None])
    fitter = _AnchorFit(
        SEQUENCE, angles, CoordinateAnchors(tuple(range(len(SEQUENCE))), coordinates[0, :, 1])
    )
    scorer = BatchEnergy(SEQUENCE, "cpu", steric="dense")
    compiled = guide.compile()
    calls = 0
    construct = fitter.builder.coordinates

    def count_geometry(batch):
        nonlocal calls
        calls += 1
        return construct(batch)

    monkeypatch.setattr(fitter.builder, "coordinates", count_geometry)
    point = _linearize(fitter, np.zeros(len(fitter.residues)), scorer, compiled)
    assert point is not None and point.rmsd < 1e-12
    expected = scorer.evaluate(coordinates, centers, angles[None])[0]
    assert point.wca == expected[0]
    assert point.total == expected.sum() + compiled(coordinates)[0]
    assert calls == 1
    stock_point = _linearize(fitter, np.zeros(len(fitter.residues)), scorer, None)
    assert stock_point is not None and stock_point.total == expected.sum()
    assert stock_point.learned == 0.0
    np.testing.assert_array_equal(stock_point.residual, point.residual)
    assert calls == 2


def test_pair_cache_rejects_coordinate_payloads_wrong_queries_and_changed_packets(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="only the four"):
        read_pair_geometry(SEQUENCE, _packet(coordinates=np.ones((1, 3))))
    path = tmp_path / "distances.npz"
    path.write_bytes(_packet())
    index = tmp_path / "index.json"
    sequence_sha = sha256(SEQUENCE.encode()).hexdigest()
    row = {
        "sequence_sha256": sequence_sha,
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "source_msa_sha256": "0" * 64,
        "path": str(path),
        "distributions_sha256": sha256(path.read_bytes()).hexdigest(),
    }
    index.write_text(
        json.dumps({"schema": pair_geometry_cache.INDEX_SCHEMA, "records": {sequence_sha: row}})
    )
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(index))
    monkeypatch.setattr(pair_geometry_cache, "require_scientific_assets", lambda _: None)
    ready, provenance = pair_geometry_cache.cached_pair_geometry(SEQUENCE, ExecutionContext())
    assert ready is not None and provenance["mode"] == "ai_pair_geometry"
    assert pair_geometry_cache.cached_pair_geometry(SEQUENCE[::-1], ExecutionContext())[0] is None
    path.write_bytes(path.read_bytes() + b"tail")
    failed = pair_geometry_cache.cached_pair_geometry(SEQUENCE, ExecutionContext())
    assert failed[0] is None and failed[1]["status"] == "rejected"


def test_guided_inputs_verify_preparation_and_never_reuse_another_query(tmp_path, monkeypatch):
    packet = tmp_path / "distances.npz"
    packet.write_bytes(_packet())
    alignment = tmp_path / "profile.a3m"
    alignment.write_text(f">query\n{SEQUENCE}\n>homolog\n{SEQUENCE}\n")
    fragments = tmp_path / "fragments.json"
    fragments.write_text("{}")
    key = sha256(SEQUENCE.encode()).hexdigest()
    index = tmp_path / "index.json"
    row = {
        "sequence_sha256": key,
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "source_msa_sha256": sha256(alignment.read_bytes()).hexdigest(),
        "path": str(packet),
        "distributions_sha256": sha256(packet.read_bytes()).hexdigest(),
        "alignment_search": {"method": "sequence-only test", "database_release": "test-release"},
        "preparation": {
            name: {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
            for name, path in (("alignment", alignment), ("fragment", fragments))
        },
    }
    index.write_text(json.dumps({"schema": pair_geometry_cache.INDEX_SCHEMA, "records": {key: row}}))
    monkeypatch.setenv("PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX", str(index))
    monkeypatch.setattr(pair_geometry_cache, "require_scientific_assets", lambda _: None)
    guide, status, inputs = pair_geometry_cache.guided_inputs(SEQUENCE, ExecutionContext())
    assert guide is not None and status["status"] == "ready"
    assert status["alignment_search"] == row["alignment_search"]
    assert inputs["alignment_path"] == alignment
    assert inputs["fragment_path"] == fragments
    assert inputs["fragment_sha256"] == row["preparation"]["fragment"]["sha256"]
    other, status, inputs = pair_geometry_cache.guided_inputs(SEQUENCE + "A", ExecutionContext())
    assert other is None and status["status"] == "unavailable" and not inputs
    fragments.write_text("changed")
    guide, status, inputs = pair_geometry_cache.guided_inputs(SEQUENCE, ExecutionContext())
    assert guide is not None and status["search_input_failure"] and not inputs


def test_generated_backup_retries_and_restores_verified_inputs(tmp_path, monkeypatch):
    from proteinlab.engine.casp import guidance_backup

    monkeypatch.setattr(pair_geometry_cache, "require_scientific_storage", lambda *paths: None)
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE", "test-release")
    cache = tmp_path / "local"
    prediction = cache / "prediction"
    prediction.mkdir(parents=True)
    alignment = cache / "query.a3m"
    alignment.write_text(f">query\n{SEQUENCE}\n>relative\nV{SEQUENCE[1:]}\n")
    payload = _packet()
    (prediction / "distributions.npz").write_bytes(payload)
    (prediction / "prediction.json").write_text(json.dumps({
        "sequence_sha256": sha256(SEQUENCE.encode()).hexdigest(),
        "distributions_sha256": sha256(payload).hexdigest(),
        "source_msa_sha256": sha256(alignment.read_bytes()).hexdigest(),
        "model_sha256": TRROSETTA_MODEL_SHA256,
        "coordinate_outputs": 0,
    }))
    remote = tmp_path / "private" / "entry.zip"
    monkeypatch.setattr(guidance_backup, "backup_location", lambda *args: remote)
    search = {"database_release": "test-release"}
    context = ExecutionContext()
    assert guidance_backup.backup_generated_entry(SEQUENCE, alignment, cache, search, context) == "unavailable"
    remote.parent.mkdir()
    assert guidance_backup.backup_generated_entry(SEQUENCE, alignment, cache, search, context) == "published"
    restored = tmp_path / "restored"
    restored.mkdir()
    index = restored / "geometry.json"
    assert guidance_backup.restore_backup(remote, restored, index, SEQUENCE, context)
    _, status, _ = pair_geometry_cache.guided_inputs(SEQUENCE, context, local_index=index)
    assert status["geometry_sha256"] == sha256(payload).hexdigest()
    remote.write_bytes(b"interrupted transfer")
    failed = tmp_path / "corrupt"
    failed.mkdir()
    assert not guidance_backup.restore_backup(remote, failed, failed / "geometry.json", SEQUENCE, context)
    assert not list(failed.iterdir())


def test_backup_waits_for_slow_drive_readback_within_fold_reserve(tmp_path, monkeypatch):
    from proteinlab.engine.casp import guidance_backup

    local = tmp_path / "local.zip"
    local.write_bytes(b"verified payload")
    remote = tmp_path / "remote.zip"
    restored = tmp_path / "restored.zip"
    run = subprocess.run
    elapsed = 0.0
    transfers = []
    latencies = {"cp": 2.5, "mv": 0.75, "head": 9.0}

    def slow_run(command, *, timeout, **kwargs):
        nonlocal elapsed
        operation = command[0]
        transfers.append(operation)
        latency = latencies[operation]
        elapsed += min(timeout, latency)
        if latency > timeout:
            raise subprocess.TimeoutExpired(command, timeout)
        return run(command, timeout=timeout, **kwargs)

    monkeypatch.setattr(guidance_backup, "monotonic", lambda: elapsed)
    monkeypatch.setattr(guidance_backup.subprocess, "run", slow_run)
    assert guidance_backup.publish_backup_file(remote, local)
    assert transfers == ["cp", "mv", "head"]
    guidance_backup.download_backup(remote, restored, 1024)
    assert restored.read_bytes() == local.read_bytes()

    limited = ExecutionContext(remaining_seconds=lambda: 20.0)
    before = elapsed
    assert not guidance_backup.publish_backup_file(remote, local, context=limited)
    assert elapsed - before == pytest.approx(8.0)
    assert remote.read_bytes() == local.read_bytes()
    assert not list(tmp_path.glob(".*.tmp"))

    transfers.clear()
    exhausted = ExecutionContext(remaining_seconds=lambda: 12.0)
    assert not guidance_backup.publish_backup_file(remote, local, context=exhausted)
    with pytest.raises(TimeoutError):
        guidance_backup.download_backup(remote, restored, 1024, context=exhausted)
    assert not transfers


def test_alignment_backup_restores_before_a_fresh_search(tmp_path, monkeypatch):
    from proteinlab.engine.casp import guidance_inputs

    monkeypatch.setattr(guidance_inputs, "require_scientific_storage", lambda *paths: None)
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE", "test-release")
    query = SEQUENCE
    hit = f"subject\t1\t{query}\tV{query[1:]}\t1e-10\n".encode()
    remote_dir = tmp_path / "mounted"
    remote_dir.mkdir()
    remote = remote_dir / "guide.zip"
    first = tmp_path / "first"
    first.mkdir()
    second = tmp_path / "second"
    second.mkdir()
    monkeypatch.setattr(
        guidance_inputs, "search_alignment",
        lambda *args: (hit, {"database_release": "test-release", "method": "blastp"}),
    )
    context = ExecutionContext()
    alignment, search = guidance_inputs._automatic_alignment(
        query, first, first, context, lambda _: None, remote
    )
    assert alignment is not None
    assert search["status"] == "searched"

    def forbidden_search(*args):
        pytest.fail("A verified alignment backup should prevent repeating the search")

    monkeypatch.setattr(guidance_inputs, "search_alignment", forbidden_search)
    recovered, search = guidance_inputs._automatic_alignment(
        query, second, second, context, lambda _: None, remote
    )
    assert recovered == alignment
    assert search["status"] == "restored-search-alignment"
    assert (second / "alignment.json").is_file()


@pytest.mark.parametrize("with_packet", [False, True])
def test_pending_writeback_recovers_without_folding(tmp_path, monkeypatch, with_packet):
    from proteinlab.engine.casp import generated_cache, guidance_backup, guidance_inputs

    monkeypatch.setenv("PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT", str(tmp_path / "mount"))
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE", "test-release")
    monkeypatch.setattr(guidance_inputs, "require_scientific_storage", lambda *paths: None)
    monkeypatch.setattr(generated_cache, "require_scientific_storage", lambda *paths: None)
    monkeypatch.setattr(pair_geometry_cache, "require_scientific_storage", lambda *paths: None)
    root = tmp_path / "generated"
    monkeypatch.setattr(guidance_inputs, "automatic_cache_root", lambda: root)
    remote = tmp_path / "guide.zip"
    cache = root / sha256(SEQUENCE.encode()).hexdigest()
    cache.mkdir(parents=True)
    payload = f">query\n{SEQUENCE}\n>relative\nV{SEQUENCE[1:]}\n"
    search = {"database_release": "test-release"}
    alignment = cache / "alignment.json"
    alignment.write_text(json.dumps({
        "sequence_sha256": cache.name, "alignment_sha256": sha256(payload.encode()).hexdigest(),
        "a3m": payload, "search": search,
    }))
    if with_packet:
        msa = cache / "alignment.a3m"
        msa.write_text(payload)
        packet = cache / "distributions.npz"
        packet.write_bytes(_packet())
        receipt = cache / "prediction.json"
        receipt.write_text(json.dumps({
            "sequence_sha256": cache.name, "distributions_sha256": sha256(_packet()).hexdigest(),
            "source_msa_sha256": sha256(payload.encode()).hexdigest(),
            "model_sha256": TRROSETTA_MODEL_SHA256, "coordinate_outputs": 0,
        }))
        pair_geometry_cache.register_pair_geometry(
            SEQUENCE, packet, receipt, cache / "geometry.json", writable=True,
            alignment=msa, alignment_search=search,
        )
    monkeypatch.setattr(guidance_inputs, "backup_location", lambda *args: None)
    monkeypatch.setattr(guidance_backup, "backup_location", lambda *args: None)
    if with_packet:
        guidance_backup.backup_generated_entry(SEQUENCE, msa, cache, search, ExecutionContext())
    else:
        guidance_inputs._automatic_alignment(SEQUENCE, cache, cache, ExecutionContext(), lambda _: None, None)
    marker = cache / guidance_backup.BACKUP_PENDING
    assert marker.read_text() == SEQUENCE
    guidance_inputs.retry_pending_backup()
    assert marker.is_file()
    monkeypatch.setattr(guidance_inputs, "backup_location", lambda *args: remote)
    monkeypatch.setattr(guidance_backup, "backup_location", lambda *args: remote)
    guidance_inputs.retry_pending_backup()
    assert not marker.exists()
    if with_packet:
        restore = tmp_path / "restored"
        restore.mkdir()
        assert guidance_backup.restore_backup(remote, restore, restore / "geometry.json", SEQUENCE, ExecutionContext())
        assert (restore / "distributions.npz").read_bytes() == packet.read_bytes()
    else:
        assert remote.with_suffix(".alignment.json").read_bytes() == alignment.read_bytes()


def test_generated_cache_evicts_oldest_unleased_entry(tmp_path, monkeypatch):
    from proteinlab.engine.casp import generated_cache

    monkeypatch.setattr(generated_cache, "require_scientific_storage", lambda *paths: None)
    monkeypatch.setenv("PROTEINLAB_CASP_GENERATED_CACHE_MIB", "1")
    current = ExecutionContext()
    root = tmp_path / "generated"
    sequences = ["AGTGAALVAGAT", "VGTGAALVAGAT", "IGTGAALVAGAT"]
    entries = [root / sha256(sequence.encode()).hexdigest() for sequence in sequences]
    with generated_cache.generated_cache_entry(root, sequences[0], current):
        (entries[0] / "payload").write_bytes(b"0" * (384 * 1024))
        with generated_cache.generated_cache_entry(root, sequences[1], current):
            (entries[1] / "payload").write_bytes(b"1" * (384 * 1024))
        assert entries[0].is_dir() and entries[1].is_dir()
        with generated_cache.generated_cache_entry(root, sequences[2], current):
            (entries[2] / "payload").write_bytes(b"2" * (384 * 1024))
        assert entries[0].is_dir() and entries[2].is_dir()
        assert not entries[1].exists()
    monkeypatch.setenv("PROTEINLAB_CASP_GENERATED_CACHE_MIB", "0")
    with generated_cache.generated_cache_entry(root, sequences[2], current):
        assert (entries[2] / "payload").is_file()
    assert sorted(item.name for item in root.iterdir()) == [".cache.lock"]
