import json
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from proteinlab.engine.casp import pair_geometry_cache
from proteinlab.engine.casp.inputs import PreparedInput
from proteinlab.engine.casp.pair_geometry import (
    OUTPUT_BINS,
    TRROSETTA_MODEL_SHA256,
    read_pair_geometry,
)
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.search import CaspConfig, fold
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.structure import validate_geometry

SEQUENCE = "AGTGAALVAGAT"


def _packet(**extra):
    rng = np.random.default_rng(8039)
    n = len(SEQUENCE)
    data = {name: rng.uniform(0.01, 1, (n, n, bins)) for name, bins in OUTPUT_BINS.items()}
    data["dist"][..., 1:21] *= 4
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
        compact_pivots=True,
        coordinate_method="prefix-cpu",
        seed=8,
        config=CaspConfig(trajectories=4, refine=False, device="cpu"),
        budget=ExecutionBudget(max_evaluations=43, max_wall_ms=30000),
        context=ExecutionContext(progress=points.append),
    )
    assert result.evaluations == points[-1].evaluations == 43
    assert validate_geometry(result.selected).valid
    assert np.isfinite(result.selected_objective.raw_components["restraint"])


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
    monkeypatch.setattr(pair_geometry_cache, "require_scientific_storage", lambda _: None)
    ready, provenance = pair_geometry_cache.cached_pair_geometry(SEQUENCE, ExecutionContext())
    assert ready is not None and provenance["mode"] == "ai_pair_geometry"
    assert pair_geometry_cache.cached_pair_geometry(SEQUENCE[::-1], ExecutionContext())[0] is None
    path.write_bytes(path.read_bytes() + b"tail")
    failed = pair_geometry_cache.cached_pair_geometry(SEQUENCE, ExecutionContext())
    assert failed[0] is None and failed[1]["status"] == "rejected"
