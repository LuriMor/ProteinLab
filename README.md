# ProteinLab

Independent continuous 3D protein-folding project. Phases 0–4 provide isolated local infrastructure, typed persistence/execution contracts and the graphite composer/workspace foundation. The current build adds a real initial Mol* backbone preview. Folding solvers remain unavailable.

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

`/` opens the composer with exactly Examples/Saved tabs. Type a plain sequence or paste one validated FASTA record; drag or tap sourced palette cards to insert, then reorder/remove residues with drag or keyboard/touch controls. Long drafts retain their complete text and show the current ordered-control window. The palette highlights present residues and reveals one lazily mounted CCD free-component viewer with source properties; the connected peptide preview remains separate.

Title and sequence edits autosave to the database after a 500 ms debounce, under a stable draft UUID. Navigation flushes pending writes, failures expose Retry, and a per-tab journal preserves unsaved edits and browser-only settings through reload. Saved can reopen drafts and actual run histories. New draft preserves the previous entry before clearing the composer. Historical run snapshots remain unchanged.

Examples are exact read-only Chignolin 1UAO, Trp-cage TC5b 1L2Y and Villin headpiece 1VII constructs. [Construct provenance and hashes](codex/logs/phase-04/backend.md). All solver options and Fold it remain unavailable until trusted implementations pass their gates. Advanced consumes the published schema/default-policy metadata and retains compatible overrides; no parameters are invented for unavailable solvers.

`/workspace` opens an empty workspace; `/workspace/{run_id}` reads actual run metadata or displays its missing/unavailable state. Back/Forward preserves composer edits and the selected library tab. Keyboard, touch, Escape, reduced motion, solid-surface fallback, and long-input behavior are verified on desktop and narrow Chromium layouts. `/status` retains local diagnostics outside product navigation.

Browser tests record only UUIDs allocated by their own test pages and automatically remove unchanged no-run drafts on the managed local instance. Cleanup checks exact content/timestamps and preserves modified entries, entries with runs, and all examples. Results/manifests are retained in ignored test output; other origins skip deletion. `scripts/cleanup_browser_drafts.py <draft-cleanup-input.json>` can replay a recorded managed-local cleanup. It never performs a broad user-entry deletion. [Composer verification](codex/logs/phase-04/frontend.md) · [Independent source/API/save-race checks](codex/logs/phase-04/independent.md)

## Initial molecular geometry

Typing a valid sequence prepares a real initial N/CA/C/O backbone through `POST /api/v1/previews`. Mol* loads those coordinates and synchronizes residue selection with the sequence strip; Fit view, rotation and zoom operate on the molecule. This is unoptimized geometry, not a predicted fold. The preview endpoint supports up to 256 residues and a 64 KiB request body on this development host, returning errors rather than truncating input. Chemistry and preview endpoints work without a database connection.

The same geometry runs directly from Python:

```python
from proteinlab.engine.geometry import build_backbone
from proteinlab.engine.structure import export_mmcif, validate_geometry

model = build_backbone("ACDEFGHIKLMNPQRSTVWY")
report = validate_geometry(model)
cif_text = export_mmcif(model)
```

Coordinates use ångströms; internal torsions use radians. Undefined terminal angles are `None`. Omega belongs to the incoming peptide bond. Exported PDB/mmCIF files contain only the modeled backbone atoms. Separate CCD-derived side-chain centers and Cβ references support modeling and handedness checks; they are not extra exported atoms. Full side-chain geometry, Pro ring closure, pH-dependent charges and chemical/thermodynamic validity remain outside this representation.

Small source snapshots and their licenses/attribution are bundled with the engine. Verify them offline with `.venv/bin/python scripts/acquire_phase3_data.py`. Use `--download` only to reproduce the pinned upstream inputs; changed upstream bytes leave the bundled snapshot intact and require a deliberate data revision. The Top8000 values are percentile contours. Their validation and uniform favored-center proposal do not establish an empirical probability density or a torsion energy. [Scientific provenance and limitations](codex/logs/phase-03/science.md) · [Independent numerical verification](codex/logs/phase-03/independent-science.md) · [Live viewer evidence](codex/logs/phase-03/viewer.md)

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
