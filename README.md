# ProteinLab

Independent continuous 3D protein-folding project. Phases 0–11 provide the composer, a sourced six-term molecular score, independently implemented simulated annealing, genetic and replica exchange algorithms and a full-page Mol* workspace for saved backbone and heavy-atom results. Real runs persist settings, progress, structures and metrics.

## Local setup

Requires Python 3.12+, PostgreSQL server binaries (`initdb`, `pg_ctl`), and Linux Node 22.12+. Tested on Python 3.12.3, PostgreSQL 16 and Linux Node 24.13.0. From the repository root:

```bash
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

The repository excludes local databases, credentials, engine installations and downloaded scientific datasets. Follow the engine setup links below and the MJ data instructions to provision them separately. Small attributed scientific reference files needed by the application are included. The project has not yet been assigned a license; bundled third-party material retains its own notices and terms.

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

`/` opens the scientific landing page; Launch Workspace opens the existing composer at `/workspace` with exactly Examples/Saved tabs. Type a plain sequence or paste one validated FASTA record; drag or tap sourced palette cards to insert, then reorder/remove residues with drag or keyboard/touch controls. Long drafts retain their complete text and show the current ordered-control window. The palette highlights present residues and reveals one lazily mounted CCD free-component viewer with source properties; the connected peptide preview remains separate.

Title and sequence edits autosave to the database after a 500 ms debounce, under a stable draft UUID. Navigation flushes pending writes, failures expose Retry, and a per-tab journal preserves unsaved edits and browser-only settings through reload. Saved can reopen drafts and actual run histories. New draft preserves the previous entry before clearing the composer. Historical run snapshots remain unchanged.

Examples are exact read-only Chignolin 1UAO, Trp-cage TC5b 1L2Y and Villin headpiece 1VII constructs. [Construct provenance and hashes](codex/logs/phase-04/backend.md). Simulated annealing, genetic search and replica exchange are available after verified MJ data installation; the GA→REMC→SA→heavy-atom hybrid is available. Advanced consumes the published schema/default-policy metadata and retains compatible overrides; no parameters are invented for unavailable solvers.

The native catalogue offers Rosetta (Monte Carlo), RosettaCM (Template-Based) and QUARK (Replica Exchange Monte Carlo) when their pinned installations verify. RosettaCM searches a seven-chain experimental template library. The native engines show their predicted backbone in Mol* and expose the original engine PDB in the download menu. Native scratch uses the verified E: scientific volume. [Rosetta setup](backend/engines/rosetta/README.md) · [RosettaCM setup](backend/engines/rosettacm/README.md) · [QUARK setup](backend/engines/quark/README.md)

`/workspace` opens the sequence composer; `/workspace/{run_id}` loads the saved best-scored backbone and measured optimizer/chemistry data. Sequence and physical atom picking support residue/range selection with actual bonded-atom details. Fixed controls offer representation/color, Advanced, used inputs, title autosave, saved history and verified PDB/mmCIF downloads; narrow layouts use collapsible panels. Reload/revisit reads stored outputs. Interrupted jobs remain explicit and Retry creates a separate history. Back/Forward preserves composer edits and the selected library tab. Keyboard, touch, Escape, reduced motion, solid-surface fallback, and long-input behavior are verified on desktop and narrow Chromium layouts. `/status` retains local diagnostics outside product navigation.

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

## Molecular score and simulated annealing

Install the verified MJ table locally before starting the API/worker:

```bash
.venv/bin/python scripts/acquire_phase5_data.py --mj-only --download
```

The source installer verifies the exact primary table against pinned hashes. Its source payload/table remain ignored because redistribution terms were not established. The small derived CC BY 4.0 empirical torsion histogram is bundled; `scripts/acquire_phase5_data.py --download` reproduces it from the pinned observations. Installed wheels use `PROTEINLAB_MJ_DATA=/absolute/path/to/mj1996-table3.json`.

The six enabled terms are backbone sterics, MJ contacts, screened electrostatics, empirical torsion, backbone hydrogen bonds and backbone solvation. Their raw units and reduced contributions are saved separately. The environment is fixed at 298.15 K, pH 7 dominant charges and 0.10 M electrolyte. This exploratory reduced score is not physical free energy or native-fold accuracy. Centroids are proxies; side-chain excluded volume, complete atomic reconstruction and refinement remain later work. [Sources and assumptions](codex/logs/phase-05/score-integration.md).

SA, GA and REMC default to 512 evaluations / 20 seconds, with a 50-residue limit for new submissions; historical64-residue snapshots remain readable/reusable. Optional Advanced controls use the published search and positive energy-weight schema. Runs record exact effective inputs, seed, scientific versions, actual counters and termination. Reproduce a fully resolved saved snapshot without HTTP or PostgreSQL:

```bash
.venv/bin/python scripts/fold.py snapshot.json --output .local/my-direct-fold
```

The output directory must be new. It contains the snapshot, measured progress, objective/metrics and actual PDB/mmCIF artifacts with hashes. Ctrl+C cooperatively cancels. GA records real population statistics, wrapped torsion diversity and exact genotype repeats; REMC records its effective reduced-temperature ladder, neighboring swaps and observed lineages/traversals; returning to a previous algorithm restores its compatible saved settings/seed/budget for reuse. For live end-to-end verification, `scripts/verify_folding.py --output .local/my-fold-verification` creates retained scientific test runs (`--algorithm ga`, `--algorithm remc` or `--algorithm hybrid`) and verifies direct/worker parity, persisted progress, export parsing, reuse and running cancellation. `scripts/measure_score.py` diagnoses fixed synthetic decoys without native reference data. [Phase 5 evidence](codex/logs/phase-05/integration.md). The frozen `codex/benchmarks/classical-smoke-v1.json` and `scripts/benchmark_folding.py` retain every seed, resolved snapshot and output for subsequent equal-evaluation algorithm comparisons; these optimization measurements do not establish native accuracy.

## Contracts and execution

The backend exposes `/v1/algorithms`, `/v1/entries`, `/v1/runs` and run artifact/cancellation endpoints. `GET /v1/runs/{run_id}/analysis` verifies saved artifacts and supplies residue mapping, actual exported atoms, torsions, Cα contacts/radius of gyration, backbone exposure and saved optimizer trace without rerunning search. Missing explicit-hydrogen/per-residue energy metrics remain explicit. Stage-aware `/v1/runs/{run_id}/reference` supplies independently cached producer structures, confidence, available PAE and verified Cα agreement; POST queues/retries through the existing worker, GET never requests inference. Through Vite, use `/api/v1/...`. Domain responses use a typed success/error envelope; health/readiness keep their bootstrap payloads. Algorithm definitions come from PostgreSQL, and availability requires an enabled version whose saved manifest matches trusted installed code. Installed `sa-backbone-v1`, `ga-backbone-v1` and `remc-backbone-v1` share checksum-verified science data; `hybrid-backbone-heavy-v1` adds sourced rotamer reconstruction and packing. No test solver is installed in the application.

Run snapshots preserve normalized sequence, resolved parameters, seed, computational budgets, implementation/schema/default-policy and scientific versions. Title changes preserve reuse identity; computational changes create distinct histories. Compatible queued/running requests share work, while completed reuse requires intact artifacts. Original requested overrides remain separate from effective values. Entry sequence edits do not alter historical snapshots.

`proteinlab.engine.run_solver` is the independent Python entry point for a fully resolved snapshot and trusted registry. It imports no HTTP/database modules. The local worker claims persisted queued work under a PostgreSQL advisory lock and reconciles interrupted runs after worker restart. Cancellation and wall deadlines use cooperative checkpoints. The molecular SA implementation counts initialization, temperature calibration and proposals, retains its best valid state and reserves time for serialization without bypassing the hard wall deadline.

Regenerate frontend DTOs and route constants after API changes:

```bash
.venv/bin/python scripts/generate_contract.py
.venv/bin/python scripts/generate_contract.py --check
```

The local exporter reads FastAPI OpenAPI without a database connection. It generates `frontend/src/api.generated.ts`; unsupported schema constructs fail generation. It is scoped to the project's DTO shapes, not a general OpenAPI client generator. Availability requires both the trusted implementation and exact scientific data; missing MJ data leaves SA unavailable.

- [Project requirements and reading order](codex/project-descriptions/PROJECT.md)
- [Implementation phases](codex/goals/PHASES.md) and [implementation prompt](codex/goals/IMPLEMENTATION-PROMPT.md)
- [UI contract](codex/designs/UI.md) and [reference images](codex/designs/REFERENCES.md)
- [Phase 0 evidence](codex/logs/phase-00/) and [agent state](context/agent/SESSION.md)

Python package: `src/proteinlab/`. React frontend: `frontend/`. The legacy AlphaFold checkout is a separate project.

Phase 9 saves six hybrid stages with separate coarse and atomic score domains. Mol* computes DSSP from saved coordinates and supports cartoon, cartoon + atoms, element/sequence/secondary-structure colors, backbone H-bond proxies and declared disulfides. [Phase 9 evidence](codex/logs/phase-09/integration.md). Phase 10 implements the revised ≤50-residue automatic AI comparison: exact AlphaFold Database matches, then ESMFold v1 REST with explicit producer labels and cached originals.

Run submission queues the same normalized sequence for folding and independent AI reference retrieval. The reference worker checks for an exact AlphaFold Database match, then uses official ESMFold v1 inference when needed. Saved references are reused across algorithms and can appear before folding finishes. The comparison uses the selected saved model once compatible coordinates are available. Build the pinned metric executable with `.venv/bin/python scripts/install_usalign.py` (requires g++). Verify the integration with `.venv/bin/python scripts/verify_ai_comparison.py --output .local/evidence/my-ai-check`. [Reference integration](codex/logs/phase-10/integration.md) · [CASP benchmark](docs/CASP_BENCHMARK.md)

The workspace uses a static viewport, docked project library, heavy-atom composer and shared results viewport with either or both models, source-aware picking and immutable histories. [Frontend refinement](codex/designs/FRONTEND-REFINEMENT.md) · [Browser verification](codex/logs/phase-10/frontend-refinement.md)

Composer previews use actual source-reconstructed heavy atoms by default, with implicit hydrogens and no optimization claim. API `POST /v1/previews` retains a backward-compatible backbone default and accepts `representation: "heavy_atom"`. SA/GA/REMC stored backbone outputs remain exactly as generated; hybrid saves distinct reconstructed/refined heavy stages. No renderer invents missing atoms.

## Reports and final verification

The existing Download menu includes PDF for the selected saved stage. `GET /api/v1/runs/{run_id}/report?stage=refined` downloads the same actual report (omit stage for the optimized backbone). It verifies original structures and uses cached AI data only; no fold/inference runs on export. Reports include inputs/seed/versions, separate score domains, measured plots and coordinate figures, geometry, available confidence/agreement and limitations. Runtime ReportLab and dev PDFium are locked. [Report and full acceptance evidence](codex/logs/phase-11/acceptance.md).

```bash
PROTEINLAB_TEST_USALIGN=.local/tools/USalign .venv/bin/pytest -q -Werror
.venv/bin/python scripts/generate_contract.py --check
.venv/bin/alembic check
.venv/bin/python scripts/dev.py status
```

For read-only PDF browser verification, use the fixture environment variables documented in [the browser record](codex/logs/phase-11/frontend.md), selecting existing completed runs with cached references. All generated verification output belongs under ignored `.local/evidence/`. Phase12/AlphaFold1 remains deferred; no training/weights are needed to run the completed app.
