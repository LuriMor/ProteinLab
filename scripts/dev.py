#!/usr/bin/env python3
"""Start, stop and inspect this checkout's PostgreSQL, API, worker and Vite processes."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import local_db
from dotenv import dotenv_values
from stage_hybrid_runtime import stage_optional_hybrid_runtime

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".local" / "dev"
STATE = RUNTIME / "processes.json"
WORKER_READY = RUNTIME / "worker.ready"
PORTS = {"database": 55432, "api": 8000, "frontend": 5174}


def identity(pid: int) -> dict | None:
    """Start ticks prevent signaling an unrelated process after PID reuse."""
    try:
        proc = Path(f"/proc/{pid}")
        fields = (proc / "stat").read_text().split(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {
            "pid": pid,
            "started": fields[19],
            "command": (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0"),
            "cwd": str((proc / "cwd").resolve(strict=True)),
        }
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def matches(record: dict) -> bool:
    return identity(record["pid"]) == record


def save(state: dict) -> None:
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


@contextmanager
def locked():
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (RUNTIME / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def occupied(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def database_identity() -> dict | None:
    try:
        pid = int((local_db.DATA / "postmaster.pid").read_text().splitlines()[0])
    except (FileNotFoundError, ValueError, IndexError):
        return None
    record = identity(pid)
    if (
        record
        and record["command"][1:] == ["-D", str(local_db.DATA)]
        and Path(record["command"][0]).name == "postgres"
    ):
        return record
    return None


def linux_node() -> str:
    candidates = []
    found = shutil.which("node")
    if found:
        candidates.append(Path(found))
    candidates.extend(
        sorted(
            (Path.home() / ".nvm" / "versions" / "node").glob("v*/bin/node"),
            key=lambda path: tuple(int(part) for part in path.parents[1].name[1:].split(".")),
            reverse=True,
        )
    )
    for candidate in candidates:
        if str(candidate).startswith("/mnt/") or candidate.suffix == ".exe":
            continue
        result = subprocess.run(
            [str(candidate), "--version"], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            version = tuple(int(part) for part in result.stdout.strip().lstrip("v").split("."))
            if version >= (22, 12, 0):
                return str(candidate.resolve())
    raise RuntimeError("Linux Node >=22.12 is required; install/use it through nvm first")


def wait_ready(url: str, record: dict, expected: dict | None = None) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if not matches(record):
            raise RuntimeError(f"Process exited before readiness: {url}; inspect .local/dev logs")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200 and (expected is None or json.load(response) == expected):
                    return
        except (URLError, TimeoutError, ConnectionError, ValueError):
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {url}; inspect .local/dev logs")


def worker_ready(record: dict) -> bool:
    try:
        return WORKER_READY.read_text() == f"{record['pid']}\n"
    except FileNotFoundError:
        return False


def wait_worker(record: dict) -> None:
    deadline = time.monotonic() + 20
    while matches(record) and time.monotonic() < deadline:
        if worker_ready(record):
            return
        time.sleep(0.1)
    raise RuntimeError("Worker did not become ready; inspect .local/dev/worker.log")


def spawn(name: str, command: list[str], cwd: Path, *, env: dict[str, str] | None = None) -> dict:
    with (RUNTIME / f"{name}.log").open("ab") as output:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    deadline = time.monotonic() + 1
    while process.poll() is None:
        record = identity(process.pid)
        # Linux can briefly expose an empty /proc cmdline for a just-started child.
        if record and record["command"][0]:
            return record
        if time.monotonic() >= deadline:
            # This direct child is still owned by Popen and has no registered identity.
            process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    f"Could not reap {name} after process identity timed out"
                ) from error
            raise RuntimeError(
                f"{name} did not publish its process identity; inspect .local/dev/{name}.log"
            )
        time.sleep(0.01)
    raise RuntimeError(f"{name} exited immediately; inspect .local/dev/{name}.log")


def stop_record(name: str, record: dict) -> None:
    current = identity(record["pid"])
    if current is None:
        return
    if current != record:
        raise RuntimeError(f"Refusing to stop {name}: recorded process identity changed")
    if name == "database":
        if database_identity() != record:
            raise RuntimeError("Refusing to stop an unrecognized PostgreSQL instance")
        local_db.run("pg_ctl", "-D", str(local_db.DATA), "-w", "stop", "-m", "fast")
        return
    os.kill(record["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 10
    while matches(record) and time.monotonic() < deadline:
        time.sleep(0.1)
    if matches(record):
        raise RuntimeError(f"{name} did not stop after SIGTERM; no force kill attempted")


def ensure_hybrid_assets(settings: dict, state: dict, created: list[str]) -> None:
    """Restore an opt-in, pinned Drive mount before starting the app worker."""
    url = settings.get("PROTEINLAB_CASP_DRIVE_INDEX_URL")
    if not url:
        return
    expected = settings.get("PROTEINLAB_CASP_DRIVE_INDEX_SHA256", "")
    if len(expected) != 64 or set(expected) - set("0123456789abcdef"):
        raise RuntimeError("Hybrid Drive index requires a pinned SHA-256")
    root = Path(settings.get("PROTEINLAB_CASP_PAIR_GEOMETRY_ROOT", ""))
    if not root.is_absolute() or not root.resolve().is_relative_to(Path("/dev/shm")):
        raise RuntimeError("Hybrid Drive mount must be an absolute RAM path under /dev/shm")
    if root.is_mount():
        return
    if state.get("hybrid_assets") and matches(state["hybrid_assets"]):
        raise RuntimeError("The managed Hybrid asset process has no mounted filesystem")
    work = Path("/dev/shm/proteinlab-hybrid-mount")
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = work / (expected + ".json")
    if not index.is_file() or sha256(index.read_bytes()).hexdigest() != expected:
        with urlopen(url, timeout=30) as response:
            raw = response.read(64 * 1024 * 1024 + 1)
        if len(raw) > 64 * 1024 * 1024 or sha256(raw).hexdigest() != expected:
            raise RuntimeError("Hybrid Drive index failed SHA-256 verification")
        index.write_bytes(raw)
    # The optional mount adapter is tiny; install its pinned wheel only in RAM.
    packages = work / "packages"
    if not (packages / "mfusepy.py").is_file():
        install_env = dict(os.environ, TMPDIR=str(work))
        subprocess.run([
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps",
            "--require-hashes", "--target", str(packages),
            "-r", str(ROOT / "scripts/requirements-drive.txt"),
        ], env=install_env, check=True, stdout=subprocess.DEVNULL)
    mount_env = dict(os.environ)
    mount_env["PYTHONPATH"] = str(packages) + os.pathsep + mount_env.get("PYTHONPATH", "")
    state["hybrid_assets"] = spawn("hybrid_assets", [
        sys.executable, str(ROOT / "scripts/drive_assets.py"), "mount",
        "--index", str(index), "--sha256", expected,
        "--mountpoint", str(root), "--cache-mib", "16",
    ], Path("/"), env=mount_env)
    save(state)
    created.append("hybrid_assets")
    deadline = time.monotonic() + 15
    while matches(state["hybrid_assets"]) and time.monotonic() < deadline:
        if root.is_mount():
            return
        time.sleep(0.1)
    raise RuntimeError("Hybrid Drive mount did not become ready; inspect .local/dev/hybrid_assets.log")


def start() -> None:
    state = load()
    # Validate all ports before launching anything; unknown listeners are never adopted/killed.
    database = database_identity()
    for name, port in PORTS.items():
        recognized = database if name == "database" else state.get(name)
        if occupied(port) and not (recognized and matches(recognized)):
            raise RuntimeError(f"Port {port} occupied by an unrecognized {name} process")
    for name, record in state.items():
        if identity(record["pid"]) is not None and not matches(record):
            raise RuntimeError(f"Stored {name} PID belongs to another process; inspect {STATE}")
    if not local_db.DATA.exists() or not (ROOT / ".env").exists():
        raise RuntimeError("Run scripts/local_db.py init and alembic upgrade head first")
    settings = dotenv_values(ROOT / ".env")
    for key in (
        "PROTEINLAB_SCIENTIFIC_ROOT", "PROTEINLAB_SCIENTIFIC_READ_ROOT", "PROTEINLAB_MJ_DATA",
        "PROTEINLAB_CASP_PAIR_GEOMETRY_ROOT", "PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX",
        "PROTEINLAB_CASP_DRIVE_INDEX_SHA256",
        "PROTEINLAB_CASP_TRROSETTA_MODEL", "PROTEINLAB_CASP_TRROSETTA_PACKAGES",
        "PROTEINLAB_CASP_ALIGNMENT_INDEX", "PROTEINLAB_CASP_BLASTP",
        "PROTEINLAB_CASP_BLAST_DATABASE", "PROTEINLAB_CASP_BLAST_DATABASE_RELEASE",
        "PROTEINLAB_CASP_BLAST_FALLBACK_DATABASE", "PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE",
        "PROTEINLAB_CASP_COLABFOLD_URL", "PROTEINLAB_CASP_COLABFOLD_AGENT",
        "PROTEINLAB_CASP_COLABFOLD_RELEASE",
        "PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT", "PROTEINLAB_CASP_GENERATED_CACHE_MIB",
    ):
        if settings.get(key):
            os.environ.setdefault(key, settings[key])
    node = linux_node()
    vite = ROOT / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite.exists():
        raise RuntimeError("Install the locked frontend dependencies with Linux npm ci first")
    created = []
    try:
        try:
            ensure_hybrid_assets(settings, state, created)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"Hybrid Drive input mount unavailable: {error}", file=sys.stderr)
        if not state.get("worker") or not matches(state["worker"]):
            stage_optional_hybrid_runtime(settings)
        if database is None:
            local_db.start()
            database = database_identity()
            if database is None:
                raise RuntimeError("Unable to verify project PostgreSQL process")
            created.append("database")
        state["database"] = database
        save(state)
        if not state.get("api") or not matches(state["api"]):
            state["api"] = spawn(
                "api",
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "proteinlab.backend.app:create_app",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                ],
                ROOT,
            )
            created.append("api")
            save(state)
        wait_ready("http://127.0.0.1:8000/ready", state["api"], {"status": "ready"})
        if not state.get("worker") or not matches(state["worker"]):
            WORKER_READY.unlink(missing_ok=True)
            # Match the benchmark's BLAS settings for short, repeated matrix operations.
            worker_env = dict(os.environ)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                worker_env.setdefault(name, "1")
            state["worker"] = spawn(
                "worker",
                [
                    sys.executable,
                    "-m",
                    "proteinlab.backend.worker",
                    "--ready-file",
                    str(WORKER_READY),
                ],
                ROOT,
                env=worker_env,
            )
            created.append("worker")
            save(state)
        wait_worker(state["worker"])
        if not state.get("frontend") or not matches(state["frontend"]):
            state["frontend"] = spawn(
                "frontend",
                [node, str(vite), "--host", "127.0.0.1", "--port", "5174", "--strictPort"],
                ROOT / "frontend",
            )
            created.append("frontend")
            save(state)
        wait_ready("http://127.0.0.1:5174/", state["frontend"])
        wait_ready("http://127.0.0.1:5174/api/ready", state["frontend"], {"status": "ready"})
    except BaseException:
        for name in reversed(created):
            stop_record(name, state[name])
            state.pop(name)
            save(state)
        raise
    print("ProteinLab ready: http://127.0.0.1:5174 (API8000, PostgreSQL55432)")


def stop() -> None:
    state = load()
    for name in ("frontend", "worker", "api", "database", "hybrid_assets"):
        record = state.get(name)
        if record:
            stop_record(name, record)
            state.pop(name)
            save(state)
    WORKER_READY.unlink(missing_ok=True)
    print("Managed ProteinLab services stopped; database files and credentials preserved")


def status() -> None:
    state = load()
    for name, port in PORTS.items():
        record = state.get(name)
        if record and matches(record):
            label = f"running pid={record['pid']}"
        elif occupied(port):
            label = "port occupied outside lifecycle manager"
        else:
            label = "stopped"
        print(f"{name}: {label} (127.0.0.1:{port})")
    worker = state.get("worker")
    if worker and matches(worker):
        label = "ready" if worker_ready(worker) else "starting"
        print(f"worker: {label} pid={worker['pid']}")
    else:
        print("worker: stopped")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status"])
    args = parser.parse_args()
    try:
        with locked():
            {"start": start, "stop": stop, "status": status}[args.action]()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
