<p align="center">
  <img src="docs/assets/banner.png" alt="ProteinLab — from sequence to structure" width="100%">
</p>

<p align="center">
  <strong>Build a sequence · Explore a fold · Compare structures</strong><br>
  A hands-on workspace for classical protein folding and structural analysis.
</p>

<p align="center">
  <a href="#the-workflow">Workflow</a> &nbsp;•&nbsp;
  <a href="#demo">Demo</a> &nbsp;•&nbsp;
  <a href="#folding-methods">Algorithms</a> &nbsp;•&nbsp;
  <a href="#benchmark">Benchmark</a> &nbsp;•&nbsp;
  <a href="#get-started">Get started</a>
</p>

## The workflow

ProteinLab brings sequence design, classical folding and 3D analysis into one workspace. Enter an amino-acid sequence, choose an available algorithm and its inputs, and **Fold it**. Reopen saved projects and runs, explore their structures, and compare them with an independent AI reference.

| 🧬 Build | ⚙️ Fold | 🔬 Explore |
|:---|:---|:---|
| Type or paste a sequence, or start from an example. | Choose a method and adjust its available settings. | Inspect the saved model, plots and downloads. |

<p align="center"><img src="frontend/public/landing/sequence.webp" alt="ProteinLab sequence builder with algorithm selector and amino-acid palette" width="100%"><br><sub>The sequence composer and molecular preview.</sub></p>

ProteinLab requests an exact-sequence **AlphaFold Database** reference when available, otherwise **ESMFold**. Compare either reference with a classical result in the same viewer. AlphaFold DB models are generally produced by AlphaFold 2; ESMFold is a different model. Agreement with either prediction is not experimental accuracy.

## Demo

**Project walkthrough — coming soon.**

<!-- Upload the demo to GitHub, then replace this comment and the line above with its video URL. -->

## Folding methods

| Method | How it searches | Search-space strategy |
|:---|:---|:---|
| **Simulated annealing** | Perturbs backbone angles and gradually cools the search. | Retains a single current structure and its best result. |
| **Genetic algorithm** | Evolves a population through selection, crossover and mutation. | Recombines promising candidate torsions. |
| **Replica exchange Monte Carlo** | Runs replicas at different temperatures and swaps neighbors. | Higher-temperature replicas can escape local basins. |
| **ProteinLab hybrid** | Runs GA → REMC → SA, then reconstructs and refines heavy atoms. | Combines population, temperature and local searches. |
| **Rosetta Abinitio** | Inserts short fragments, samples with Monte Carlo and relaxes selected structures. | Fragment libraries and staged scoring narrow the search. |
| **RosettaCM** | Finds suitable templates with HH-suite, then assembles and refines a model. | Aligned template segments constrain assembly; no match can mean no model. |
| **QUARK QE** | Uses sequence/profile-derived fragments, replica exchange, clustering and refinement. | Fragment selection and clustering reduce the candidates retained. |

The first four are ProteinLab implementations; the last three use separately installed native tools. **Rosetta** was used on [CASP3 targets](https://pubmed.ncbi.nlm.nih.gov/10526365/); **QUARK** was used in [CASP9 and CASP10](https://seq2fun.dcmb.med.umich.edu/QUARK/). These are historical contexts, not claims that this project entered CASP or reproduces those original configurations. SA, GA and REMC are general search methods, not specific CASP editions.

### Energy and scoring

ProteinLab's approximate backbone score combines **steric clashes**, **Miyazawa–Jernigan contacts**, **screened electrostatics**, **torsion preferences**, **backbone hydrogen bonds** and **solvation**. Its hybrid uses a separate heavy-atom packing objective. Rosetta and QUARK use their own native scoring functions; their scores are not directly interchangeable. A lower optimization score does not prove a correct fold. [Scoring details](codex/logs/phase-05/score-integration.md)

### Computational cost

The search spaces are continuous; these are operation-level bounds, not a percentage of all possible folds or a guarantee of convergence. Let **L** be sequence length, **E(L)** time for one score evaluation, **W(L)** its workspace, **B** the number of evaluations, **P** population size and **R** replicas. Pairwise scoring can be quadratic in atom count; actual cost depends on the terms and implementation.

| Method | Time | Working space | Scope |
|:---|:---|:---|:---|
| SA | O(B · E(L)) | O(L + W(L)) | Scoring and one current chain; excludes saved traces. |
| GA | O(B · E(L) + B · L) | O(P · L + W(L)) | Candidate generation and scoring; diversity diagnostics add O(P²L) time and temporary space per recorded population. |
| REMC | O(B · E(L) + B) | O(R · L + W(L)) | Live replicas; excludes recorded trajectories. |
| Hybrid | Sum of its GA, REMC, SA and atomic-packing stages | Peak of stage workspaces plus retained outputs | Packing has its own budget and cost. |
| Rosetta Abinitio | O(Σₘ (L−m+1) Fₘ m) for a direct fragment scan | O(Σₘ (L−m+1) K m) for retained fragments | Plus scoring, relaxation, library and decoys. |
| RosettaCM | O(LH) per query–template HMM comparison | O(LH) for a full DP matrix | Plus template database, fragment assembly and refinement. |
| QUARK QE | Up to O(JRCM · Eₙ(L)) for native proposals | O(RL + SL) coordinates | Plus preprocessing, scoring buffers and clustering. |

For native methods, **m** is fragment length, **Fₘ** donor windows, **K** retained fragments, **H** template HMM length, **J** independent searches, **C** cycles, **M** moves per replica per cycle, **S** retained samples and **Eₙ** native score cost. A full pairwise sample-clustering table adds O(S²L) time and O(S²) space. [Native cost and assumptions](docs/CASP_BENCHMARK.md#theoretical-cost)

## The 3D workspace

<p align="center"><img src="frontend/public/landing/visualization.webp" alt="ProteinLab molecular workspace showing a classical structure and an ESMFold comparison" width="100%"><br><sub>A saved run alongside its independent ESMFold reference.</sub></p>

[Mol*](https://molstar.org/) renders saved structures with rotation, zoom, residue selection, representation and color controls, plus optional backbone hydrogen bonds and disulfide bonds. Result panels show available energy, geometry, contact and comparison plots. Download available **PDB**, **mmCIF** and **PDF** reports; native runs can also provide their original PDB. [Explore the workflow](docs/PROJECT_WORKFLOW.md)

## Benchmark

Retrospective local runs use CASP target sequences and compare selected models to experimental structures. The chart shows **TM-score × 100**, not percentage of residues correct. Higher indicates better global agreement. The small panel, different native budgets and concurrent workloads do not establish a general ranking.

![Bar chart of selected-model TM scores for three CASP targets, including a template-supported RosettaCM result](docs/assets/casp-benchmark.png)

T1152-D1, T1006-D1 and T0815-D1 are from **CASP15, CASP13 and CASP11**, respectively. RosettaCM's T1006 result used a suitable template; its other two searches produced no model. QUARK runs are in progress and are not plotted. These are retrospective tests using domain boundaries for T1152 and T1006, not official CASP submissions. [Protocol, metrics, run times and limitations](docs/CASP_BENCHMARK.md)

## Get started

**Requirements:** Linux/WSL, Python 3.12+, PostgreSQL server binaries (`initdb`, `pg_ctl`) and Linux Node.js 22.12+. Native engines have additional Linux x86-64, storage and licensing requirements.

```bash
git clone https://github.com/LuriMor/ProteinLab.git
cd ProteinLab
python3 -m venv .venv
.venv/bin/python -m pip install uv==0.13.13
.venv/bin/uv sync --locked
.venv/bin/python scripts/local_db.py init
.venv/bin/alembic upgrade head
cd frontend && npm ci && cd ..
.venv/bin/python scripts/acquire_phase5_data.py --mj-only --download
.venv/bin/python scripts/dev.py start
```

Open **[localhost:5174](http://127.0.0.1:5174)**. Use `.venv/bin/python scripts/dev.py status` or `stop` to manage the local services. The MJ installer fetches and verifies separately licensed scientific data; without it, dependent ProteinLab solvers stay unavailable. [Full setup and checks](PROJECT_DETAILS.md#local-setup)

### Native engines and data

The large executables, databases, fragment libraries, credentials and generated results are **not stored in Git**. Install only the engines you need, then restart the API and worker. Availability depends on verified files and local resources.

The current native-engine adapters require the project's specific mounted E: scientific volume at `/mnt/proteinlab-ssd`; installing their files alone on another machine is not yet sufficient. See the engine guides for the current paths and setup limitations.

- [Rosetta 3.15 setup](backend/engines/rosetta/README.md) — native executable, database, VALL and PSIPRED.
- [RosettaCM setup](backend/engines/rosettacm/README.md) — Rosetta, HH-suite and a local template library.
- [QUARK QE setup](backend/engines/quark/README.md) — native suite, NR and fragment datasets; check its academic-use terms.

Small attributed scientific reference assets are included. Third-party software and data retain their own licenses; a project license has not yet been selected.

## Under the hood

**React + TypeScript** provide the sequence editor and Mol* viewer. The **FastAPI** backend validates inputs and serves projects, runs and saved structures; a local worker runs the selected engine. The frontend fetches the sequence, progress, structures and metrics from the API, and the viewer renders the actual saved coordinates.

**PostgreSQL** stores `entries` (projects and sequences), `algorithms` / `algorithm_versions`, `runs` / `run_results`, `artifacts`, and cached `reference_predictions` / `reference_artifacts`. Alembic manages schema changes. Local credentials and database files stay outside Git. [Architecture and detailed operations](PROJECT_DETAILS.md)
