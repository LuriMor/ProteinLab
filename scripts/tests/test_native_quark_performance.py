"""Input-byte and native process checks; these do not measure folding accuracy."""

import bz2
import subprocess
from pathlib import Path

import pytest

from proteinlab.engine import quark_native
from proteinlab.engine.contracts import ExecutionCancelled, ExecutionContext
from proteinlab.engine.quark_native import (
    _prepare,
    _reuse_search_inputs,
    _run_independent_searches,
    _search_concurrency,
)


def test_reused_inputs_equal_original_bunzip_and_remain_private(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "QUARKmod").mkdir(parents=True)
    (root / "abs/mybin").mkdir(parents=True)
    work = tmp_path / "data"
    work.mkdir()
    fragments = (
        "`cp $inputdir/${i}seqfra.topse.bz2 ./${i}seqfra.topse.bz2`;\n"
        "\t`bunzip2 ${i}seqfra.topse.bz2`;"
    )
    assets = "`cp $bindir2/$f.bz2 .`;\n\t`bunzip2 $f.bz2`;"
    template = "@ff2=qw(data.dat betaorder.txt);\n" + fragments + "\n" + assets
    (root / "QUARKmod/submitquarkmod").write_text(template)
    expected = {f"{i}seqfra.topse": bytes(range(256)) * i for i in range(1, 21)}
    expected.update({"data.dat": b"native table\n", "betaorder.txt": b"0 1\n"})
    for name, content in expected.items():
        destination = work if "seqfra" in name else root / "abs/mybin"
        (destination / f"{name}.bz2").write_bytes(bz2.compress(content))
    replacements = _reuse_search_inputs(root, work, ExecutionContext())
    original = tmp_path / "original"
    optimized = tmp_path / "optimized"
    original.mkdir()
    optimized.mkdir()
    for output, changes in ((original, {}), (optimized, replacements)):
        script = f'$inputdir="{work}"; $bindir2="{root / "abs/mybin"}";\n'
        script += "for($i=1;$i<=20;$i++){\n" + changes.get(fragments, fragments) + "\n}\n"
        script += "for $f(qw(data.dat betaorder.txt)){\n" + changes.get(assets, assets) + "\n}\n"
        subprocess.run(["perl", "-e", script], cwd=output, check=True)
        assert {p.name: p.read_bytes() for p in output.iterdir()} == expected
    (optimized / "data.dat").write_bytes(b"changed by a search")
    assert (tmp_path / "search-inputs/data.dat").read_bytes() == expected["data.dat"]
    assert (original / "data.dat").read_bytes() == expected["data.dat"]
    assert (root / "QUARKmod/submitquarkmod").read_text() == template


def test_input_expansion_cancellation_starts_no_decode(tmp_path: Path) -> None:
    def checkpoint():
        raise ExecutionCancelled()

    with pytest.raises(ExecutionCancelled):
        _reuse_search_inputs(tmp_path / "unread", tmp_path, ExecutionContext(checkpoint=checkpoint))
    assert not (tmp_path.parent / "search-inputs").exists()


def test_truncated_compressed_inputs_fail_before_search(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "QUARKmod").mkdir(parents=True)
    (root / "QUARKmod/submitquarkmod").write_text("@ff2=qw(data.dat);")
    work = tmp_path / "data"
    work.mkdir()
    (work / "1seqfra.topse.bz2").write_bytes(bz2.compress(b"actual bytes")[:-5])
    with pytest.raises(EOFError):
        _reuse_search_inputs(root, work, ExecutionContext())


def test_direct_preparation_validates_by_default_and_can_delegate_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quark_native, "_profiles", lambda *args: {})
    monkeypatch.setattr(quark_native, "_materialize", lambda *args: None)
    monkeypatch.setattr(quark_native, "_run", lambda *args: 17)
    monkeypatch.setattr(quark_native, "_require_outputs", lambda *args: None)
    monkeypatch.setattr(quark_native, "_validate_secondary", lambda *args: None)
    (tmp_path / "seq.fasta").write_text(">query\nAAAAAAAAAAAAAAAAAAAA\n")
    (tmp_path / "1seqfra.topse.bz2").write_bytes(bz2.compress(b"fragment")[:-5])
    with pytest.raises(EOFError):
        _prepare(tmp_path, tmp_path, tmp_path, tmp_path, ExecutionContext())
    assert _prepare(
        tmp_path, tmp_path, tmp_path, tmp_path, ExecutionContext(), validate_fragments=False
    ) == {"fragment_picking_elapsed": 17}


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "", " 2"])
def test_invalid_concurrency_fails_closed(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES", value)
    with pytest.raises(ValueError, match="positive integer"):
        _search_concurrency(5)


def test_concurrency_preserves_default_and_never_adds_searches(monkeypatch) -> None:
    monkeypatch.delenv("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES", raising=False)
    assert _search_concurrency(5) == 5
    monkeypatch.setenv("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES", "8")
    assert _search_concurrency(5) == 5


def test_bounded_scheduler_runs_every_search_without_overlap(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES", "1")
    scripts = []
    for index in range(4):
        script = tmp_path / f"search{index}.pl"
        script.write_text(
            'mkdir("active") or die "searches overlapped";\n'
            f'open(my $f, ">done{index}"); print $f "{index}"; close($f);\n'
            'select(undef, undef, undef, 0.01); rmdir("active") or die "cleanup";\n'
        )
        scripts.append(script)
    _run_independent_searches(scripts, tmp_path, ExecutionContext())
    assert [p.read_text() for p in sorted(tmp_path.glob("done*"))] == ["0", "1", "2", "3"]


def test_failure_does_not_launch_queued_search(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES", "1")
    failing = tmp_path / "first.pl"
    queued = tmp_path / "queued.pl"
    failing.write_text('print "upstream failure"; exit(7);')
    queued.write_text('open(my $f, ">started"); close($f);')
    with pytest.raises(RuntimeError, match="status 7: upstream failure"):
        _run_independent_searches([failing, queued], tmp_path, ExecutionContext())
    assert not (tmp_path / "started").exists()


def test_cancelled_bounded_search_reaped_and_queue_not_started(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES", "1")
    scripts = []
    for index in range(2):
        script = tmp_path / f"search{index}.pl"
        script.write_text(f'open(my $f, ">pid{index}"); print $f "$$"; close($f); sleep(60);')
        scripts.append(script)

    def checkpoint():
        if (tmp_path / "pid0").exists():
            raise ExecutionCancelled()

    with pytest.raises(ExecutionCancelled):
        _run_independent_searches(scripts, tmp_path, ExecutionContext(checkpoint=checkpoint))
    assert not Path(f"/proc/{(tmp_path / 'pid0').read_text()}").exists()
    assert not (tmp_path / "pid1").exists()
