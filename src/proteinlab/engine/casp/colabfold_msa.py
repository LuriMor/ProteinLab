"""Bounded single-query UniRef retrieval through the ColabFold MSA API."""

import fcntl
import gzip
import io
import json
import os
import re
import tarfile
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep, time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from proteinlab.engine.casp.pair_inference import condition_alignment
from proteinlab.engine.contracts import ExecutionContext

_MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
_MAX_A3M_BYTES = 16 * 1024 * 1024
_ACTIVE_STATES = {"PENDING", "RUNNING", "UNKNOWN"}
_TICKET_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_response(
    endpoint: str, agent: str, body: bytes | None, limit: int,
    context: ExecutionContext, deadline: float,
) -> bytes:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    request = Request(endpoint, data=body, headers={"User-Agent": agent})
    with build_opener(_NoRedirect()).open(request, timeout=min(remaining, 4.0)) as response:
        payload = bytearray()
        while len(payload) <= limit:
            context.checkpoint()
            if monotonic() >= deadline:
                raise TimeoutError
            block = response.read1(min(65536, limit + 1 - len(payload)))
            if not block:
                return bytes(payload)
            payload.extend(block)
    raise ValueError("ColabFold response exceeds its byte limit")


def _uniref_payload(archive: bytes, sequence: str) -> bytes | None:
    with gzip.GzipFile(fileobj=io.BytesIO(archive)) as source:
        uncompressed = source.read(_MAX_ARCHIVE_BYTES + 1)
    if len(uncompressed) > _MAX_ARCHIVE_BYTES:
        raise ValueError("Expanded MSA archive exceeds its byte limit")
    with tarfile.open(fileobj=io.BytesIO(uncompressed), mode="r:") as result:
        member = result.getmember("uniref.a3m")
        if not member.isfile() or member.size > _MAX_A3M_BYTES:
            raise ValueError("Invalid UniRef alignment member")
        stream = result.extractfile(member)
        if stream is None:
            raise ValueError("Unreadable UniRef alignment member")
        with stream:
            rows, _, _ = condition_alignment(stream.read(_MAX_A3M_BYTES + 1))
    if rows[0] != sequence:
        raise ValueError("UniRef alignment query differs")
    if len(rows) < 2:
        return None
    return "".join(f">row{i}\n{row}\n" for i, row in enumerate(rows)).encode("ascii")


def _previous_ticket(path: Path, identity: str) -> str | None:
    try:
        with path.open("rb") as stream:
            saved = json.loads(stream.read(4096))
        ticket = saved["id"]
        if (
            saved["identity"] == identity and 0 <= time() - saved["created"] < 1800
            and _TICKET_ID.fullmatch(ticket)
        ):
            return ticket
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _save_ticket(path: Path, identity: str, ticket: str) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump({"identity": identity, "id": ticket, "created": time()}, stream)
    temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remote_alignment(
    sequence: str, cache: Path, context: ExecutionContext, deadline: float,
) -> tuple[bytes | None, dict]:
    host = os.environ["PROTEINLAB_CASP_COLABFOLD_URL"].rstrip("/")
    agent = os.getenv("PROTEINLAB_CASP_COLABFOLD_AGENT")
    release = os.getenv("PROTEINLAB_CASP_COLABFOLD_RELEASE") or "UniRef snapshot undisclosed"
    parsed = urlsplit(host)
    if (
        not agent or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
        or (parsed.scheme != "https" and not (
            parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        ))
    ):
        return None, {"status": "remote-configuration-invalid"}
    meta = {"method": "colabfold-uniref", "database_release": release, "network_requests": 0}
    if deadline - monotonic() < 6:
        return None, {**meta, "status": "remote-budget-unavailable"}
    identity = sha256(f"{host}\n{release}\n{sequence}".encode()).hexdigest()
    path = cache / "colabfold-ticket.json"

    def get(endpoint: str, limit: int, body: bytes | None = None) -> bytes:
        meta["network_requests"] += 1
        return _read_response(f"{host}/{endpoint}", agent, body, limit, context, deadline)

    try:
        with (cache.parent / ".colabfold.lock").open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None, {**meta, "status": "remote-busy"}
            if ticket := _previous_ticket(path, identity):
                status = json.loads(get(f"ticket/{ticket}", 4096))["status"]
            else:
                submitted = json.loads(get(
                    "ticket/msa", 4096, urlencode({"q": f">101\n{sequence}\n", "mode": "all"}).encode()
                ))
                status = submitted["status"]
                ticket = submitted.get("id", "")
                if status == "RATELIMIT":
                    return None, {**meta, "status": "remote-rate-limited"}
                if not _TICKET_ID.fullmatch(ticket):
                    raise ValueError("Invalid ColabFold ticket ID")
                _save_ticket(path, identity, ticket)
            while status in _ACTIVE_STATES:
                poll_at = monotonic() + 5
                while monotonic() < poll_at:
                    context.checkpoint()
                    if monotonic() >= deadline:
                        raise TimeoutError
                    sleep(min(0.25, max(0.0, poll_at - monotonic())))
                status = json.loads(get(f"ticket/{ticket}", 4096))["status"]
            if status != "COMPLETE":
                path.unlink(missing_ok=True)
                return None, {**meta, "status": "remote-rejected"}
            archive = get(f"result/download/{ticket}", _MAX_ARCHIVE_BYTES)
            alignment = _uniref_payload(archive, sequence)
            path.unlink(missing_ok=True)
            return alignment, {**meta, "archive_sha256": sha256(archive).hexdigest()}
    except HTTPError as error:
        if error.code in {404, 410}:
            path.unlink(missing_ok=True)
        status = "remote-rate-limited" if error.code == 429 else "remote-unavailable"
    except TimeoutError:
        status = "remote-timeout"
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError):
        status = "remote-unavailable"
    return None, {**meta, "status": status}
