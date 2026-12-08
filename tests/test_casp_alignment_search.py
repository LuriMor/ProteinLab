import io
import json
import tarfile
from time import monotonic

import pytest

from proteinlab.engine.casp import alignment_search, colabfold_msa
from proteinlab.engine.contracts import ExecutionContext

QUERY = "ACDEFGHIKLMNPQRSTVWY"
HOMOLOGS = tuple(QUERY[i:] + QUERY[:i] for i in range(1, 9))


def _blast_report(rows):
    return "".join(f"subject{i}\t1\t{QUERY}\t{row}\t1e-12\n" for i, row in enumerate(rows)).encode()


def _uniref_archive(rows):
    content = (">101\n" + QUERY + "\n" + "".join(f">hit{i}\n{row}\n" for i, row in enumerate(rows))).encode()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as output:
        header = tarfile.TarInfo("uniref.a3m")
        header.size = len(content)
        output.addfile(header, io.BytesIO(content))
    return archive.getvalue()


def test_larger_local_database_replaces_shallow_primary_and_skips_remote(tmp_path, monkeypatch):
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_DATABASE_RELEASE", "Swiss-Prot")
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE", "NR-verified")
    monkeypatch.setenv("PROTEINLAB_CASP_COLABFOLD_URL", "https://example.test")
    stages = []

    def local(sequence, work, context, fallback, deadline):
        assert sequence == QUERY
        return (
            _blast_report(HOMOLOGS if fallback else HOMOLOGS[:1]),
            {"database_release": "NR-verified" if fallback else "Swiss-Prot"},
        )

    def forbidden(*args):
        pytest.fail("Adequate local alignment must not be uploaded")

    monkeypatch.setattr(alignment_search, "remote_alignment", forbidden)
    payload, metadata = alignment_search.retrieve_alignment(
        QUERY, tmp_path, ExecutionContext(), stages.append, local
    )
    assert payload.startswith(f">row0\n{QUERY}\n".encode())
    assert metadata["source"] == "fallback"
    assert metadata["database_release"] == "NR-verified"
    assert metadata["network_requests"] == 0
    assert metadata["rows"] == 9
    assert alignment_search.search_receipt_current(metadata)
    assert stages == ["casp_search_sequences", "casp_build_alignment"] * 2
    monkeypatch.setenv("PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE", "new")
    assert not alignment_search.search_receipt_current(metadata)


def test_colabfold_alignment_is_conditioned_and_cache_identity_tracks_release(tmp_path, monkeypatch):
    monkeypatch.setenv("PROTEINLAB_CASP_COLABFOLD_URL", "https://example.test")
    monkeypatch.setenv("PROTEINLAB_CASP_COLABFOLD_AGENT", "ProteinLab workspace test")
    cache = tmp_path / "query"
    cache.mkdir()
    work = cache / "work"
    work.mkdir()
    calls = []

    def response(url, agent, body, limit, context, deadline):
        calls.append(url)
        if url.endswith("/ticket/msa"):
            assert b"mode=all" in body
            return json.dumps({"id": "id_1", "status": "COMPLETE"}).encode()
        assert url.endswith("/result/download/id_1")
        return _uniref_archive(HOMOLOGS)

    monkeypatch.setattr(colabfold_msa, "_read_response", response)
    payload, meta = alignment_search.retrieve_alignment(
        QUERY, work, ExecutionContext(), lambda _: None,
        lambda *_: (b"", {"database_release": "Swiss-Prot"}),
    )
    assert payload.startswith(f">row0\n{QUERY}\n".encode())
    assert meta["source"] == "colabfold"
    assert meta["network_requests"] == 2
    assert meta["database_release"] == "UniRef snapshot undisclosed"
    assert alignment_search.search_receipt_current(meta)
    assert len(calls) == 2
    assert not (cache / "colabfold-ticket.json").exists()


def test_remote_timeout_keeps_ticket_for_next_fold_and_rejects_a_different_query(tmp_path, monkeypatch):
    monkeypatch.setenv("PROTEINLAB_CASP_COLABFOLD_URL", "https://example.test")
    monkeypatch.setenv("PROTEINLAB_CASP_COLABFOLD_AGENT", "ProteinLab workspace test")
    cache = tmp_path / "query"
    cache.mkdir()
    calls = []

    def response(url, agent, body, limit, context, deadline):
        calls.append(url)
        if url.endswith("/ticket/msa"):
            return b'{"id":"known","status":"COMPLETE"}'
        if url.endswith("/ticket/known"):
            return b'{"status":"COMPLETE"}'
        if len(calls) == 2:
            raise TimeoutError
        return _uniref_archive(HOMOLOGS)

    monkeypatch.setattr(colabfold_msa, "_read_response", response)
    deadline = monotonic() + 12
    payload, meta = colabfold_msa.remote_alignment(QUERY, cache, ExecutionContext(), deadline)
    assert payload is None and meta["status"] == "remote-timeout"
    payload, meta = colabfold_msa.remote_alignment(QUERY, cache, ExecutionContext(), deadline)
    assert payload is not None and meta["network_requests"] == 2
    assert calls[2].endswith("/ticket/known")
    with pytest.raises(ValueError, match="query differs"):
        colabfold_msa._uniref_payload(_uniref_archive(HOMOLOGS), QUERY[::-1])


@pytest.mark.parametrize(
    ("remote_response", "incomplete"),
    [
        ((None, {"status": "remote-timeout", "network_requests": 2}), True),
        ((f">query\n{QUERY}\n>hit\n{HOMOLOGS[2]}\n".encode(), {"network_requests": 2}), False),
    ],
)
def test_weak_primary_is_preserved_when_remote_provider_cannot_improve_it(
    remote_response, incomplete, tmp_path, monkeypatch,
):
    monkeypatch.setenv("PROTEINLAB_CASP_COLABFOLD_URL", "https://example.test")
    monkeypatch.setattr(alignment_search, "remote_alignment", lambda *_: remote_response)
    report = _blast_report(HOMOLOGS[:2])
    payload, meta = alignment_search.retrieve_alignment(
        QUERY, tmp_path, ExecutionContext(), lambda _: None,
        lambda *_: (report, {"database_release": "Swiss-Prot"}),
    )
    assert payload == alignment_search.project_hits(QUERY, report.decode())
    assert meta["source"] == "local"
    assert meta["network_requests"] == 2
    assert meta["search_incomplete"] is incomplete
    assert alignment_search.search_receipt_current(meta) is not incomplete
