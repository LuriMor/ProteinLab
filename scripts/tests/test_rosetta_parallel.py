import sys
from pathlib import Path
from threading import Barrier, get_ident

import pytest

from proteinlab.engine import rosetta_native as rosetta
from proteinlab.engine.contracts import (
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Representation,
    RunSnapshot,
)


def _write_scores(work: Path, rows: list[tuple[float, str]]) -> None:
    scores = ["SCORE: total_score description"]
    for score, name in rows:
        scores.append(f"SCORE: {score} {name}")
        (work / f"{name}.pdb").write_text(f"MODEL {name} {work.name}\n")
    (work / "scores.fsc").write_text("\n".join(scores))


def test_parallel_decoys_keep_the_same_ensemble_and_winner_at_each_worker_count(
    tmp_path, monkeypatch
):
    coordinator = get_ident()
    base_seed = 2**31 - 3
    expected_seed_order = [base_seed, 1_000_000, 2_000_003, 3_000_006]
    params = rosetta.RosettaParameters(decoy_count=4, cycle_multiplier=7)

    def replay(workers):
        work = tmp_path / f"workers-{workers}"
        work.mkdir()
        for name in rosetta.FOLD_INPUTS:
            (work / name).write_text(name)

        barrier = Barrier(2, timeout=3) if workers == 2 else None

        def run(command, directory, log, child):
            assert get_ident() != coordinator
            assert directory.parent == work
            assert log == "AbinitioRelax.log"
            assert command[command.index("-nstruct") + 1] == "1"
            assert command[command.index("-abinitio:increase_cycles") + 1] == "7"
            assert command[command.index("-multithreading:total_threads") + 1] == "1"
            assert "-relax:fast" in command
            assert "-out:chtimestamp" in command
            seed = int(command[command.index("-jran") + 1])
            index = expected_seed_order.index(seed)
            assert directory.name == f"decoy-{index + 1:03d}"
            for name in rosetta.FOLD_INPUTS:
                assert (directory / name).resolve() == work / name
            if barrier is not None:
                barrier.wait()
            child.checkpoint()
            name = "P_00000001" if index == 3 else "S_00000001"
            _write_scores(directory, [([0, -3, -3, -100][index], name)])
            (directory / log).write_text(
                "protocols.moves.TrialCounter: trials= 1234; accepts=0.5\n"
            )
            return 33

        completed = []

        def progress(count):
            assert get_ident() == coordinator
            completed.append(count)

        monkeypatch.setattr(rosetta, "native_worker_count", lambda *_args, **_kwargs: workers)
        monkeypatch.setattr(rosetta, "_run", run)
        model, score, count, metrics = rosetta._fold_parallel(
            tmp_path, work, params, base_seed, ExecutionContext(), progress=progress
        )
        assert completed == sorted(set(completed))
        assert completed[-1] == 4
        assert score == -3
        assert count == 3
        assert metrics["native_worker_count"] == ("count", workers)
        assert metrics["native_decoy_seeds"] == ("integer", expected_seed_order)
        assert metrics["native_decoy_scores"] == ("REU", [0, -3, -3, None])
        assert metrics["native_selected_seed"] == ("integer", 1_000_000)
        assert metrics["native_decoy_centroid_trials"] == ("count", [1234] * 4)
        return model.read_bytes()

    assert replay(1) == replay(2) == b"MODEL S_00000001 decoy-002\n"


@pytest.mark.parametrize("version", ["rosetta-3.15-abrelax-v1", rosetta.ROSETTA_VERSION])
def test_historical_rosetta_version_runs_one_serial_invocation(tmp_path, monkeypatch, version):
    events = []
    invocation = []
    snapshot = RunSnapshot(
        sequence="ACDEFGHIK",
        algorithm_id="rosetta",
        implementation_version=version,
        parameter_schema_version=rosetta.SCHEMA_VERSION,
        default_policy_version=rosetta.POLICY_VERSION,
        parameters={"decoy_count": 2, "cycle_multiplier": 4},
        seed=2**31 + 7,
        budget=ExecutionBudget(max_evaluations=1, max_wall_ms=100),
        representation=Representation.BACKBONE,
        science=rosetta.SCIENCE,
    )
    monkeypatch.setattr(rosetta, "_predict_secondary_structure", lambda *_: 1)
    monkeypatch.setattr(rosetta, "_pick_fragments", lambda *_: 2)

    def run(command, directory, log, context):
        invocation.append(command)
        assert directory == tmp_path
        _write_scores(directory, [(1, "S_00000001"), (-2, "S_00000002")])
        return 3

    monkeypatch.setattr(rosetta, "_run", run)
    result = rosetta._predict(
        snapshot, ExecutionContext(progress=events.append), tmp_path, tmp_path
    )
    assert len(invocation) == 1
    command = invocation[0]
    assert command[command.index("-nstruct") + 1] == "2"
    assert command[command.index("-jran") + 1] == "7"
    assert "-out:chtimestamp" not in command
    assert [event.step for event in events] == [0, 1, 2]
    assert result.objective.total == -2
    assert result.pdb.startswith(b"MODEL S_00000002")
    assert result.metrics["decoy_count"].value == 2
    assert "native_worker_count" not in result.metrics


def test_abrelax_stage_timestamps_measure_a_midnight_boundary(tmp_path):
    log = tmp_path / "AbinitioRelax.log"
    stamped_markers = [
        ("2026-12- 6 23:59:54", "Stage 1"),
        ("2026-12- 6 23:59:54", "Stage 2"),
        ("2026-12- 6 23:59:57", "Stage 3"),
        ("2026-12- 6 23:59:59", "Stage 4"),
        ("2026-12- 7  0: 0: 2", "Finished Abinitio"),
    ]
    log.write_text(
        "core.init: [2026-12- 6 23:59:50:] Checking for fconfig files in pwd\n"
        + "".join(
            f"protocols.abinitio: [{timestamp}:] \n===\n   {marker}\n"
            for timestamp, marker in stamped_markers
        )
        + "protocols.relax.FastRelax: [2026-12- 7  0: 0: 8:] CMD: repeat 46.2\n"
        + "protocols.relax.FastRelax: [2026-12- 7  0: 1: 1:] CMD: endrepeat -3.4\n"
        + "protocols.abinitio.AbrelaxApplication: [2026-12- 7  0: 1: 2:] Finished _0001 in 68 seconds.\n"
    )
    assert rosetta._tracer_stage_seconds(log.read_text()) == {
        "stage_1": 0,
        "stage_2": 3,
        "stage_3": 2,
        "stage_4": 3,
        "full_atom_and_output": 60,
        "initialization_before_stage_1": 4,
        "full_atom_before_fast_relax": 6,
        "fast_relax_script": 53,
        "finalization_after_fast_relax": 1,
    }
    log.write_text(log.read_text().replace("Stage 4", "Stage 5"))
    assert rosetta._tracer_stage_seconds(log.read_text()) is None


def test_abinitio_keeps_the_first_25_nine_mers_at_each_position(tmp_path):
    source = tmp_path / rosetta.FOLD_INPUTS[2]

    def library(depth):
        return b"".join(
            f"position: {position:12d} neighbors: {depth:12d}\n\n".encode()
            + b"".join(
                f" 1abc A {rank:5d} G L  -71.748  175.515 -179.154\n".encode() * 9 + b"\n"
                for rank in range(depth)
            )
            for position in (1, 2)
        )

    original = library(200)
    source.write_bytes(original)
    compact = rosetta._abinitio_frag9(source, ExecutionContext())
    assert compact != source
    assert source.read_bytes() == original
    assert compact.read_bytes() == library(25)
    source.write_bytes(original[:-2])
    assert rosetta._abinitio_frag9(source, ExecutionContext()) == source
    assert not compact.exists()


def test_deadline_reaps_the_native_child(tmp_path):
    pid_file = tmp_path / "native.pid"

    def checkpoint():
        if pid_file.is_file() and pid_file.stat().st_size:
            raise ExecutionDeadlineExceeded

    def run(_, child):
        rosetta._run(
            [
                sys.executable,
                "-c",
                "import os,time; open('native.pid','w').write(str(os.getpid())); time.sleep(60)",
            ],
            tmp_path,
            "native.log",
            child,
        )

    with pytest.raises(ExecutionDeadlineExceeded):
        rosetta.run_native_tasks([0], ExecutionContext(checkpoint=checkpoint), 1, run)
    assert not Path(f"/proc/{pid_file.read_text()}").exists()
