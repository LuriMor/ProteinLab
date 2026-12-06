"""Native cache atomicity, isolation, invalidation and validation contracts."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from proteinlab.engine import native_prep_cache as cache
from proteinlab.engine import rosetta_native as native
from proteinlab.engine.contracts import ExecutionContext


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "SCIENTIFIC_MOUNT", tmp_path)
    monkeypatch.setattr(cache, "require_scientific_storage", lambda *paths: None)
    return tmp_path


def _validate(work):
    if (work / "prepared").read_bytes() != b"verified-output":
        raise ValueError("Invalid prepared data")


def _get(root, name, identity, calls):
    work = root / name
    work.mkdir(exist_ok=True)

    def produce():
        calls.append(name)
        (work / "prepared").write_bytes(b"verified-output")
        return 1

    cache.cached_preparation(
        "test", identity, work, ("prepared",), produce, _validate, ExecutionContext()
    )
    return work


def test_hit_copies_bytes_and_separates_sequence_and_dependency(cache_root):
    calls = []
    a = _get(cache_root, "a", {"seq": "A", "weights": "v1"}, calls)
    b = _get(cache_root, "b", {"seq": "A", "weights": "v1"}, calls)
    assert calls == ["a"]
    assert (a / "prepared").read_bytes() == (b / "prepared").read_bytes()
    (b / "prepared").write_bytes(b"private mutation")
    _get(cache_root, "c", {"seq": "A", "weights": "v1"}, calls)
    _get(cache_root, "d", {"seq": "B", "weights": "v1"}, calls)
    _get(cache_root, "e", {"seq": "A", "weights": "v2"}, calls)
    assert calls == ["a", "d", "e"]


def test_corruption_is_rebuilt(cache_root):
    calls = []
    _get(cache_root, "a", {"seq": "A"}, calls)
    artifact = next(cache_root.glob(".local/**/prepared"))
    artifact.write_bytes(b"corrupt")
    _get(cache_root, "b", {"seq": "A"}, calls)
    assert calls == ["a", "b"]


def test_symlink_artifact_is_never_reused(cache_root):
    calls = []
    _get(cache_root, "a", {}, calls)
    artifact = next(cache_root.glob(".local/**/prepared"))
    artifact.unlink()
    artifact.symlink_to(cache_root / "a/prepared")
    _get(cache_root, "b", {}, calls)
    assert calls == ["a", "b"]


def test_interrupted_producer_is_not_published(cache_root):
    work = cache_root / "work"
    work.mkdir()

    def fail():
        (work / "prepared").write_bytes(b"partial")
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        cache.cached_preparation(
            "test", {}, work, ("prepared",), fail, _validate, ExecutionContext()
        )
    assert not list(cache_root.glob(".local/**/manifest.json"))
    calls = []
    _get(cache_root, "retry", {}, calls)
    assert calls == ["retry"]


def test_invalid_producer_is_not_published(cache_root):
    work = cache_root / "work"
    work.mkdir()
    with pytest.raises(ValueError, match="Invalid prepared"):
        cache.cached_preparation(
            "test",
            {},
            work,
            ("prepared",),
            lambda: (work / "prepared").write_bytes(b"bad"),
            _validate,
            ExecutionContext(),
        )
    assert not list(cache_root.glob(".local/**/manifest.json"))


def test_concurrent_readers_produce_once(cache_root):
    calls = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        outputs = list(
            executor.map(
                lambda index: _get(cache_root, f"w{index}", {"sequence": "A"}, calls), range(4)
            )
        )
    assert len(calls) == 1
    assert all((path / "prepared").read_bytes() == b"verified-output" for path in outputs)


def test_waiting_reader_can_cancel(cache_root):
    lock = cache_root / "key.lock"
    with cache._locked(lock, ExecutionContext()):
        attempts = []

        def checkpoint():
            attempts.append(True)
            if len(attempts) > 1:
                raise RuntimeError("cancelled wait")

        with (
            pytest.raises(RuntimeError, match="cancelled wait"),
            cache._locked(lock, ExecutionContext(checkpoint=checkpoint)),
        ):
            pytest.fail("acquired an already held lock")


def test_dependency_edit_changes_fingerprint(cache_root):
    file = cache_root / "weights"
    file.write_bytes(b"version1")
    original = cache.fingerprint(file)
    file.write_bytes(b"version2")
    assert cache.fingerprint(file) != original


def test_ss2_validator_rejects_wrong_sequence_and_nonfinite(cache_root):
    ss2 = cache_root / "query.ss2"
    ss2.write_text("1 A C 0.5 0.3 0.2\n")
    native._validate_ss2(cache_root, "A")
    with pytest.raises(ValueError, match="exact sequence"):
        native._validate_ss2(cache_root, "G")
    ss2.write_text("1 A C nan 0.3 0.2\n")
    with pytest.raises(ValueError, match="invalid probabilities"):
        native._validate_ss2(cache_root, "A")


def test_fragment_validator_rejects_truncation(cache_root, monkeypatch):
    monkeypatch.setattr(native, "FRAGMENTS_PER_POSITION", 1)
    for length in (3, 9):
        content = ""
        for position in range(1, 10 - length + 1):
            content += f" position: {position} neighbors: 1\n\n"
            content += " 1abc A 1 A L -60.0 -40.0 180.0\n" * length
        (cache_root / f"query.1.{length}mers").write_text(content)
    native._validate_fragments(cache_root, "A" * 9)
    fragment = cache_root / "query.1.9mers"
    fragment.write_text(fragment.read_text().rsplit("\n", 2)[0] + "\n")
    with pytest.raises(ValueError, match="Incomplete native fragment library"):
        native._validate_fragments(cache_root, "A" * 9)


def test_picker_identity_separates_exclusions_and_models(cache_root, monkeypatch):
    work = cache_root / "work"
    work.mkdir()
    (work / "query.fasta").write_text(">query\nAAAAAAAAA\n")
    (work / "query.ss2").write_text("".join(f"{index} A C 0.8 0.1 0.1\n" for index in range(1, 10)))
    denied = work / "denied.txt"
    denied.write_text("1abc\n")
    identities = []
    dependency_version = ["pinned"]
    monkeypatch.setattr(
        native,
        "fingerprint",
        lambda path: (
            path.read_text()
            if path.name in {"denied.txt", "query.ss2", "query.fasta"}
            else dependency_version[0]
        ),
    )
    monkeypatch.setattr(native, "tree_fingerprint", lambda *args: dependency_version[0])
    monkeypatch.setattr(
        native, "cached_preparation", lambda namespace, identity, *args: identities.append(identity)
    )
    native._pick_fragments(cache_root, work, ExecutionContext(), None)
    native._pick_fragments(cache_root, work, ExecutionContext(), denied)
    denied.write_text("2xyz\n")
    native._pick_fragments(cache_root, work, ExecutionContext(), denied)
    dependency_version[0] = "changed"
    native._pick_fragments(cache_root, work, ExecutionContext(), denied)
    assert len({str(identity) for identity in identities}) == 4
    assert identities[0]["denied_pdb_sha256"] is None
    assert identities[1]["denied_pdb_sha256"] == "1abc\n"
    assert identities[2]["denied_pdb_sha256"] == "2xyz\n"
    assert set(identities[3]["chemical_sha256"].values()) == {"changed"}
