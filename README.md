# ProteinLab

Independent continuous 3D protein-folding project. Phase 0 provides isolated local infrastructure and a live service-status screen. Scientific solvers and molecular rendering remain pending; installing Mol* does not implement a viewer.

## Local setup

Requires Python 3.12+, PostgreSQL server binaries (`initdb`, `pg_ctl`), and Linux Node 22.12+. Tested on Python 3.12.3, PostgreSQL 16 and Linux Node 24.13.0. In this WSL checkout, select Linux Node explicitly:

```bash
cd /home/tai/code/proteinLab
source /home/tai/.nvm/nvm.sh
nvm use 24.13.0
python3 -m venv .venv
.venv/bin/python -m pip install uv==0.13.13
.venv/bin/uv sync --locked
.venv/bin/python scripts/local_db.py init
.venv/bin/alembic upgrade head
cd frontend
npm ci
npx playwright install chromium
```

`init` creates this checkout's private PostgreSQL cluster on `127.0.0.1:55432`, isolated database and restricted application login, and a mode-0600 `.env` containing generated credentials. It refuses to overwrite an existing cluster or `.env`. PostgreSQL data/logs and local secrets are ignored. `.env.example` documents external database configuration without usable credentials. The application role owns its development database/schema so it can run migrations; it has no server administration privileges. Existing host PostgreSQL and other services remain untouched.

Start, inspect or stop all project services from the repository root:

```bash
.venv/bin/python scripts/dev.py start
.venv/bin/python scripts/dev.py status
.venv/bin/python scripts/dev.py stop
```

`start` reuses the initialized PostgreSQL cluster and starts one API and one Vite process. It finds a compatible Linux Node on PATH or under nvm. Repeating `start` keeps the same processes; `stop` stops only identified project processes and preserves the database and credentials. Unknown listeners cause a clear failure instead of replacement. Readiness failures roll back only processes launched by that invocation. PID records and logs live under ignored `.local/dev/`. Migrate with `.venv/bin/alembic upgrade head` after schema changes before starting.

Open [local frontend](http://127.0.0.1:5174). API [health](http://127.0.0.1:8000/health) is independent of DB state; [readiness](http://127.0.0.1:8000/ready) requires a real DB connection and current migration revision. Vite proxies `/api/` to the backend. Ports are loopback PostgreSQL 55432, API 8000 and frontend 5174; strict frontend port preserves the existing service on 5173. Remote-device access is unverified.

The centralized command uses those fixed development ports. For diagnostics, `scripts/backend.sh` and `scripts/local_db.py` remain available, but stop managed services before starting them manually. The backend script accepts `PROTEINLAB_API_PORT`; standalone Vite accepts `PROTEINLAB_API_TARGET` for its proxy. Do not start another database instance for later phases.

## Checks

With project DB/API/frontend running:

```bash
.venv/bin/uv sync --locked
.venv/bin/ruff check src tests scripts migrations
.venv/bin/pytest -q
cd frontend
npm run build
npm run test:browser
```

Browser tests require the real backend/database and exercise desktop/narrow layouts, keyboard/touch retry and offline recovery. Generated browser screenshots/results are ignored. Production frontend build is verified separately; hosting/proxy configuration for deployment remains future work.

- [Project requirements and reading order](codex/project-descriptions/PROJECT.md)
- [Implementation phases](codex/goals/PHASES.md) and [implementation prompt](codex/goals/IMPLEMENTATION-PROMPT.md)
- [UI contract](codex/designs/UI.md) and [reference images](codex/designs/REFERENCES.md)
- [Phase 0 evidence](codex/logs/phase-00/) and [agent state](context/agent/SESSION.md)

Python package: `src/proteinlab/`. React frontend: `frontend/`. Legacy `/home/tai/code/alphaFold` remains separate.
