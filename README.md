# ProteinLab

Independent continuous 3D protein-folding project. Phases 0–2 provide isolated local infrastructure, typed persistence/execution contracts and the graphite composer/workspace foundation. Scientific solvers and molecular rendering remain pending; installing Mol* does not implement a viewer.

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

`start` reuses the initialized PostgreSQL cluster and starts one API, one bounded local worker and one Vite process. It finds a compatible Linux Node on PATH or under nvm. Repeating `start` keeps the same processes; `stop` stops only identified project processes and preserves the database and credentials. Unknown listeners cause a clear failure instead of replacement. Readiness failures roll back only processes launched by that invocation. PID records and logs live under ignored `.local/dev/`. Migrate with `.venv/bin/alembic upgrade head` after schema changes before starting.

Open [local frontend](http://127.0.0.1:5174). API [health](http://127.0.0.1:8000/health) is independent of DB state; [readiness](http://127.0.0.1:8000/ready) requires a real DB connection and current migration revision. Vite proxies `/api/` to the backend. Ports are loopback PostgreSQL 55432, API 8000 and frontend 5174; strict frontend port preserves the existing service on 5173. Remote-device access is unverified.

The centralized command uses those fixed development ports. For diagnostics, `scripts/backend.sh` and `scripts/local_db.py` remain available, but stop managed services before starting them manually. The backend script accepts `PROTEINLAB_API_PORT`; standalone Vite accepts `PROTEINLAB_API_TARGET` for its proxy. Do not start another database instance for later phases.

## Checks

With project DB/API/frontend running:

```bash
.venv/bin/uv sync --locked
.venv/bin/ruff check src tests scripts migrations
.venv/bin/python scripts/generate_contract.py --check
.venv/bin/pytest -q
cd frontend
npm run build
npm run test:browser
```

Browser tests require the real backend/database and exercise desktop/narrow layouts, keyboard/touch retry and offline recovery. Generated browser screenshots/results are ignored. Production frontend build is verified separately; hosting/proxy configuration for deployment remains future work.

## Frontend foundation

`/` opens the composer with exactly Examples/Saved tabs, live catalogue data, editable local name/sequence drafts and optional Advanced dialog. All solver options and Fold it remain unavailable until the scientific implementations pass their gates. `/workspace` opens an empty workspace; `/workspace/{run_id}` reads that run's actual metadata or displays its real unavailable/not-found state. Browser Back/Forward preserves the local draft and selected library tab within the same document. Durable draft submission/autosave and molecular previews are later increments.

Keyboard, touch, Escape, reduced motion and solid-surface fallback are verified on desktop and narrow Chromium layouts. `/status` retains local service diagnostics, outside the product navigation. No molecular result or example sequence is fabricated to fill the current empty states.

## Contracts and execution

The backend exposes `/v1/algorithms`, `/v1/entries`, `/v1/runs` and run artifact/cancellation endpoints. Through Vite, use `/api/v1/...`. Domain responses use a typed success/error envelope; health/readiness keep their bootstrap payloads. Algorithm definitions come from PostgreSQL, and availability requires an enabled version whose saved manifest matches trusted installed code. All four classical solver definitions are currently unavailable; no test solver is installed in the application.

Run snapshots preserve normalized sequence, resolved parameters, seed, computational budgets, implementation/schema/default-policy and scientific versions. Title changes preserve reuse identity; computational changes create distinct histories. Compatible queued/running requests share work, while completed reuse requires intact artifacts. Original requested overrides remain separate from effective values. Entry sequence edits do not alter historical snapshots.

`proteinlab.engine.run_solver` is the independent Python entry point for a fully resolved snapshot and trusted registry. It imports no HTTP/database modules. The local worker claims persisted queued work under a PostgreSQL advisory lock and reconciles interrupted runs after worker restart. Cancellation and wall deadlines use cooperative checkpoints; this phase's infrastructure tests produce no molecular data or scientific measurements. Later solvers must check cancellation/budgets at bounded intervals.

Regenerate frontend DTOs and route constants after API changes:

```bash
.venv/bin/python scripts/generate_contract.py
.venv/bin/python scripts/generate_contract.py --check
```

The local exporter reads FastAPI OpenAPI without a database connection. It generates `frontend/src/api.generated.ts`; unsupported schema constructs fail generation. It is scoped to the project's DTO shapes, not a general OpenAPI client generator. Current production registry contains no solver, so folding requests correctly return `algorithm_unavailable`.

- [Project requirements and reading order](codex/project-descriptions/PROJECT.md)
- [Implementation phases](codex/goals/PHASES.md) and [implementation prompt](codex/goals/IMPLEMENTATION-PROMPT.md)
- [UI contract](codex/designs/UI.md) and [reference images](codex/designs/REFERENCES.md)
- [Phase 0 evidence](codex/logs/phase-00/) and [agent state](context/agent/SESSION.md)

Python package: `src/proteinlab/`. React frontend: `frontend/`. Legacy `/home/tai/code/alphaFold` remains separate.
