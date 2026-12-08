"""Resolve exact AFDB predictions and request ESMFold for a verified miss."""

import hashlib
import http.client
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from multiprocessing import get_context
from multiprocessing.connection import Connection
from threading import Event
from time import monotonic, sleep
from urllib.parse import urlencode, urlsplit

from proteinlab.engine.reference_structure import (
    MAX_REFERENCE_RESIDUES,
    ReferenceStructure,
    parse_afdb_structure,
    parse_esmfold_structure,
    validate_reference_sequence,
)

__all__ = ["MAX_REFERENCE_RESIDUES", "REFERENCE_POLICY_VERSION", "ReferenceProvider"]

REFERENCE_POLICY_VERSION = "afdb-exact-esmfold-v1"
AFDB = "https://alphafold.ebi.ac.uk"
ESMFOLD_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"
_MAX_RESPONSE_BYTES = 1024 * 1024
_RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_AFDB_FILE = re.compile(r"/files/[A-Za-z0-9][A-Za-z0-9_.-]{0,239}")


@dataclass(frozen=True, slots=True)
class ReferenceArtifact:
    kind: str
    filename: str
    media_type: str
    content: bytes
    source_url: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass(frozen=True, slots=True)
class ExternalReference:
    sequence: str
    provider: str
    model: str
    model_id: str
    model_version: str | None
    retrieved_at: datetime
    source_url: str
    structure: ReferenceStructure
    artifacts: tuple[ReferenceArtifact, ...]
    record_version: int | None = None
    request_id: str | None = None


class ReferenceProviderError(RuntimeError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class _Response:
    status: int
    content: bytes
    request_id: str | None = None


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ReferenceProviderError("provider_timeout", "Reference provider timed out")
    return remaining


def _successful(response: _Response, provider: str) -> bytes:
    if response.status != 200:
        raise ReferenceProviderError(
            "provider_unavailable", f"{provider} returned HTTP {response.status}"
        )
    return response.content


def _afdb_file(url: object, suffix: str) -> str:
    if not isinstance(url, str):
        raise TypeError("Missing AFDB artifact URL")
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.netloc != "alphafold.ebi.ac.uk"
        or parts.query
        or parts.fragment
        or not _AFDB_FILE.fullmatch(parts.path)
        or not parts.path.endswith(suffix)
    ):
        raise ValueError("Unsupported AFDB artifact URL")
    return parts.path.rsplit("/", 1)[-1]


def _find_afdb_candidate(document: object, sequence: str) -> tuple[str, str, str] | None:
    if not isinstance(document, dict) or document["entry"]["sequence"] != sequence:
        raise ValueError("AFDB sequence lookup returned a different sequence")
    results = document["structures"]
    if not isinstance(results, list):
        raise TypeError("Invalid AFDB result list")
    # Preserve the provider's order within the bounded first page.
    for entry in results:
        summary = entry["summary"]
        identity, coverage = summary["sequence_identity"], summary["coverage"]
        if any(
            type(value) not in (int, float) or not 0 <= value <= 1 for value in (identity, coverage)
        ):
            raise ValueError("Invalid AFDB coverage or sequence identity")
        if identity != 1 or coverage != 1:
            continue
        if summary["model_format"] != "MMCIF":
            continue
        entities = summary["entities"]
        if not isinstance(entities, list):
            raise TypeError("Invalid AFDB entity list")
        if len(entities) != 1 or entities[0]["entity_poly_type"] != "POLYPEPTIDE(L)":
            continue
        chains = entities[0]["chain_ids"]
        if not isinstance(chains, list):
            raise TypeError("Invalid AFDB chain list")
        if len(chains) != 1:
            continue
        (chain,) = chains
        identifier = summary["model_identifier"]
        model_url = summary["model_url"]
        if (
            not isinstance(identifier, str)
            or not _MODEL_ID.fullmatch(identifier)
            or not isinstance(chain, str)
            or not re.fullmatch(r"[A-Za-z0-9]{1,8}", chain)
        ):
            raise ValueError("Invalid AFDB exact-match identity")
        _afdb_file(model_url, ".cif")
        return identifier, chain, model_url
    return None


class ReferenceProvider:
    def __init__(self, *, timeout_seconds: float = 120) -> None:
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Reference timeout must be positive")
        self.timeout_seconds = timeout_seconds

    def fetch(self, sequence: str) -> ExternalReference:
        """Return validated original output for a canonical sequence of at most 400 residues."""
        validate_reference_sequence(sequence)
        deadline = monotonic() + self.timeout_seconds
        try:
            try:
                reference = self._fetch_afdb(sequence, min(deadline, monotonic() + 30))
            except ReferenceProviderError as error:
                # A lookup outage is not evidence that no exact-sequence prediction can
                # be generated. Invalid AFDB model data still fails validation below.
                if error.code not in {"provider_unavailable", "provider_timeout"}:
                    raise
                reference = None
            return reference or self._fetch_esmfold(sequence, deadline)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ReferenceProviderError(
                "provider_invalid_result", "Reference provider returned invalid model data"
            ) from error

    def fetch_interruptibly(self, sequence: str, stopping: Event) -> ExternalReference | None:
        """Keep blocking provider I/O outside the managed worker's lifetime."""
        if stopping.is_set():
            return None
        context = get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        with receiver, sender:
            process = context.Process(target=_send_reference, args=(self, sequence, sender))
            try:
                process.start()
            except OSError as error:
                raise ReferenceProviderError(
                    "provider_unavailable", "Could not start reference retrieval"
                ) from error
            sender.close()
            try:
                while not stopping.is_set():
                    if receiver.poll(0.25):
                        try:
                            prediction, failure = receiver.recv()
                        except EOFError as error:
                            raise ReferenceProviderError(
                                "provider_unavailable", "Reference retrieval exited unexpectedly"
                            ) from error
                        if failure is not None:
                            raise ReferenceProviderError(*failure)
                        return prediction
                return None
            finally:
                if not stopping.is_set():
                    process.join(timeout=0.25)
                # A provider can still be waiting on DNS, TLS or a blocked read.
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1)
                    if process.is_alive():
                        process.kill()
                process.join()
                process.close()

    def _fetch_afdb(self, sequence: str, deadline: float) -> ExternalReference | None:
        checksum = hashlib.md5(sequence.encode("ascii"), usedforsecurity=False).hexdigest()
        query = urlencode({"id": checksum, "type": "md5", "rows": 10})
        result = self._request_with_retry(f"{AFDB}/api/sequence/summary?{query}", deadline)
        if result.status == 404:
            document = json.loads(result.content)
            message = document.get("message") if isinstance(document, dict) else None
            if (
                isinstance(message, str)
                and message.startswith("No results found for md5")
                and checksum in message
            ):
                return None
            raise ReferenceProviderError("provider_unavailable", "AFDB lookup endpoint not found")
        candidate = _find_afdb_candidate(json.loads(_successful(result, "AFDB")), sequence)
        if candidate is None:
            return None
        identifier, chain, model_url = candidate
        metadata_url = f"{AFDB}/api/prediction/{identifier}"
        metadata = _successful(self._request_with_retry(metadata_url, deadline), "AFDB")
        records = json.loads(metadata)
        if not isinstance(records, list):
            raise TypeError("Invalid AFDB model record list")
        (record,) = [item for item in records if item["modelEntityId"] == identifier]
        revision = record["latestVersion"]
        tool = record["toolUsed"]
        if (
            record["sequence"] != sequence
            or record["sequenceStart"] != 1
            or record["sequenceEnd"] != len(sequence)
            or record["cifUrl"] != model_url
            or type(revision) is not int
            or revision < 1
            or not isinstance(tool, str)
            or not tool.strip()
        ):
            raise ValueError("Inconsistent AFDB exact-match record")
        model = self._afdb_artifact("structure", model_url, deadline)
        plddt = (
            self._afdb_artifact("plddt", record["plddtDocUrl"], deadline)
            if record.get("plddtDocUrl") is not None
            else None
        )
        pae = (
            self._afdb_artifact("pae", record["paeDocUrl"], deadline)
            if record.get("paeDocUrl") is not None
            else None
        )
        structure, model_version = parse_afdb_structure(
            model.content,
            sequence,
            chain,
            plddt.content if plddt else None,
            pae.content if pae else None,
        )
        if tool == "AlphaFold Monomer v2.0 pipeline" and model_version != "v2.0":
            raise ValueError("AFDB producer metadata and ModelCIF version disagree")
        artifacts = (
            model,
            plddt,
            pae,
            ReferenceArtifact(
                "metadata", "afdb-producer.json", "application/json", metadata, metadata_url
            ),
        )
        return ExternalReference(
            sequence=sequence,
            provider="afdb",
            model=tool,
            model_id=identifier,
            model_version=model_version,
            retrieved_at=datetime.now(UTC),
            source_url=f"{AFDB}/entry/{identifier}",
            structure=structure,
            artifacts=tuple(artifact for artifact in artifacts if artifact is not None),
            record_version=revision,
        )

    def _afdb_artifact(self, kind: str, url: str, deadline: float) -> ReferenceArtifact:
        suffix, media_type = (
            (".cif", "chemical/x-mmcif") if kind == "structure" else (".json", "application/json")
        )
        name = _afdb_file(url, suffix)
        content = _successful(self._request_with_retry(url, deadline), "AFDB")
        return ReferenceArtifact(kind, name, media_type, content, url)

    def _fetch_esmfold(self, sequence: str, deadline: float) -> ExternalReference:
        try:
            response = self._request_with_retry(ESMFOLD_URL, deadline, sequence.encode("ascii"))
        except ReferenceProviderError as error:
            if error.code in {"provider_unavailable", "provider_timeout"}:
                raise ReferenceProviderError(
                    "esmfold_timeout"
                    if error.code == "provider_timeout"
                    else "esmfold_unavailable",
                    f"ESMFold: {error.detail}",
                ) from error
            raise
        if response.status != 200:
            raise ReferenceProviderError(
                "esmfold_timeout" if response.status in {408, 504} else "esmfold_unavailable",
                f"ESMFold returned HTTP {response.status}",
            )
        content = response.content
        structure = parse_esmfold_structure(content, sequence)
        return ExternalReference(
            sequence=sequence,
            provider="esmfold",
            model="ESMFold v1",
            model_id="esmfold_v1",
            model_version="1",
            retrieved_at=datetime.now(UTC),
            source_url=ESMFOLD_URL,
            structure=structure,
            artifacts=(
                ReferenceArtifact(
                    "structure", "esmfold-v1.pdb", "chemical/x-pdb", content, ESMFOLD_URL
                ),
            ),
            request_id=response.request_id,
        )

    def _request_with_retry(
        self, url: str, deadline: float, data: bytes | None = None
    ) -> _Response:
        for attempt in range(3):
            try:
                response = self._request(url, min(deadline, monotonic() + 30), data)
            except ReferenceProviderError as error:
                if error.code not in {"provider_unavailable", "provider_timeout"} or attempt == 2:
                    raise
            else:
                if response.status not in _RETRYABLE_HTTP or attempt == 2:
                    return response
            sleep(min(2**attempt, _remaining(deadline)))
        raise AssertionError("Unreachable retry state")

    def _request(self, url: str, deadline: float, data: bytes | None = None) -> _Response:
        # Caller URLs are fixed or validated against the canonical AFDB artifact origin.
        # Requests do not follow redirects. The same deadline applies across provider calls.
        parts = urlsplit(url)
        path = f"{parts.path}?{parts.query}" if parts.query else parts.path
        connection = http.client.HTTPSConnection(parts.hostname, timeout=_remaining(deadline))
        try:
            headers = {"User-Agent": "ProteinLab", "Accept-Encoding": "identity"}
            if data is not None:
                headers["Content-Type"] = "text/plain"
            connection.request("GET" if data is None else "POST", path, data, headers)
            socket = connection.sock
            if socket is None:
                raise OSError("Provider connection closed")
            socket.settimeout(_remaining(deadline))
            with connection.getresponse() as response:
                if response.status not in (200, 404):
                    return _Response(response.status, b"")
                declared_length = response.getheader("Content-Length")
                if (
                    declared_length is not None
                    and not 0 <= int(declared_length) <= _MAX_RESPONSE_BYTES
                ):
                    raise ReferenceProviderError(
                        "provider_invalid_result",
                        "Reference provider response exceeds the size limit",
                    )
                content = bytearray()
                while len(content) <= _MAX_RESPONSE_BYTES:
                    socket.settimeout(_remaining(deadline))
                    data_chunk = response.read1(min(65_536, _MAX_RESPONSE_BYTES + 1 - len(content)))
                    if not data_chunk:
                        break
                    content.extend(data_chunk)
                if len(content) > _MAX_RESPONSE_BYTES or (
                    declared_length is not None and len(content) != int(declared_length)
                ):
                    raise ReferenceProviderError(
                        "provider_invalid_result", "Reference provider response size is invalid"
                    )
                request_id = response.getheader("x-amzn-requestid")
                return _Response(response.status, bytes(content), request_id)
        except TimeoutError as error:
            raise ReferenceProviderError(
                "provider_timeout", "Reference provider request timed out"
            ) from error
        except (OSError, http.client.HTTPException) as error:
            raise ReferenceProviderError(
                "provider_unavailable", "Reference provider request failed"
            ) from error
        finally:
            connection.close()


def _send_reference(provider: ReferenceProvider, sequence: str, sender: Connection) -> None:
    """Send validated provider output and leave persistence to the worker."""
    with sender:
        try:
            prediction = provider.fetch(sequence)
        except ReferenceProviderError as error:
            sender.send((None, (error.code, error.detail)))
        else:
            sender.send((prediction, None))
