#!/usr/bin/env python3
"""Manage only this checkout's private PostgreSQL cluster (no sudo required)."""

import argparse
import getpass
import os
import secrets
import shutil
import subprocess
from pathlib import Path

import psycopg
from psycopg import sql

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local" / "postgres"
DATA = LOCAL / "data"
SOCKET = LOCAL / "socket"
PORT = 55432


def binary(name: str) -> str:
    candidates = sorted(Path("/usr/lib/postgresql").glob(f"*/bin/{name}"), reverse=True)
    found = shutil.which(name)
    if found:
        return found
    if candidates:
        return str(candidates[0])
    raise SystemExit(f"Install PostgreSQL server binaries first: missing {name}")


def run(name: str, *args: str) -> None:
    subprocess.run([binary(name), *args], check=True, cwd=ROOT)


def start() -> None:
    if not DATA.exists():
        raise SystemExit("Initialize this checkout's database first with: local_db.py init")
    status = subprocess.run(
        [binary("pg_ctl"), "-D", str(DATA), "status"], capture_output=True, check=False
    )
    if status.returncode == 0:
        print("Project PostgreSQL already running")
        return
    SOCKET.mkdir(mode=0o700, parents=True, exist_ok=True)
    run("pg_ctl", "-D", str(DATA), "-l", str(LOCAL / "server.log"), "-w", "start")


def initialize() -> None:
    env = ROOT / ".env"
    if DATA.exists() or env.exists():
        raise SystemExit("Refusing to overwrite an existing cluster or .env; use start instead")
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    SOCKET.mkdir(mode=0o700, exist_ok=True)
    run(
        "initdb",
        "-D",
        str(DATA),
        "--auth-local=peer",
        "--auth-host=scram-sha-256",
        "--encoding=UTF8",
        "--locale=C.UTF-8",
        "--no-instructions",
    )
    with (DATA / "postgresql.conf").open("a") as file:
        file.write(f"\nlisten_addresses = '127.0.0.1'\nport = {PORT}\n")
        file.write(f"unix_socket_directories = '{str(SOCKET).replace(chr(39), chr(39) * 2)}'\n")
    start()
    password = secrets.token_urlsafe(32)
    # Peer authentication is restricted to the current OS owner over a private socket.
    with psycopg.connect(
        host=str(SOCKET), port=PORT, dbname="postgres", user=getpass.getuser(), autocommit=True
    ) as connection:
        connection.execute(
            sql.SQL(
                "CREATE ROLE proteinlab_app LOGIN PASSWORD {} "
                "NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION"
            ).format(sql.Literal(password))
        )
        connection.execute("CREATE DATABASE proteinlab OWNER proteinlab_app")
        connection.execute("REVOKE ALL ON DATABASE proteinlab FROM PUBLIC")
    with psycopg.connect(
        host=str(SOCKET), port=PORT, dbname="proteinlab", user=getpass.getuser(), autocommit=True
    ) as connection:
        connection.execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")
        connection.execute("GRANT ALL ON SCHEMA public TO proteinlab_app")
    fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as file:
        file.write(
            f"PROTEINLAB_DATABASE_URL=postgresql+psycopg://proteinlab_app:"
            f"{password}@127.0.0.1:{PORT}/proteinlab\n"
        )
    print("Created isolated database/login and private .env (password not printed)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "start", "stop", "status"])
    action = parser.parse_args().action
    if action == "init":
        initialize()
    elif action == "start":
        start()
    elif action == "stop":
        run("pg_ctl", "-D", str(DATA), "-w", "stop", "-m", "fast")
    else:
        run("pg_ctl", "-D", str(DATA), "status")


if __name__ == "__main__":
    main()
