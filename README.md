<p align="center">
  <img src="docs/assets/proteinlab-banner-v2.png" alt="ProteinLab title beside a folded protein" width="100%">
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

<p align="center"><img src="docs/assets/readme-sequence-builder-2026-12.webp" alt="Latest ProteinLab sequence builder with examples, algorithm selection, molecular preview and amino-acid palette" width="100%"><br><sub>Start from an example, edit the sequence and choose a folding method.</sub></p>

ProteinLab requests an exact-sequence **AlphaFold Database** reference when available, otherwise **ESMFold**. Compare either reference with a classical result in the same viewer. AlphaFold DB models are generally produced by AlphaFold 2; ESMFold is a different model. Agreement with either prediction is not experimental accuracy.

## Demo

![ProteinLab project walkthrough](docs/assets/proteinlab-demo.gif)

[Watch or download the MP4](docs/assets/proteinlab-demo.mp4).

## Folding methods

| Method | How it searches | Search-space strategy |
|:---|:---|:---|
| **Simulated annealing** | Perturbs backbone angles and gradually cools the search. | Retains a single current structure and its best result. |
| **Genetic algorithm** | Evolves a population through selection, crossover and mutation. | Recombines promising candidate torsions. |
| **Replica exchange Monte Carlo** | Runs replicas at different temperatures and swaps neighbors. | Higher-temperature replicas can escape local basins. |
| **ProteinLab hybrid** | Runs GA → REMC → SA, then reconstructs and refines heavy atoms. | Combines population, temperature and local searches. |
| **ProteinLab-CASP Classical** | Samples continuous backbone torsions with fragment and population-based proposals. | Uses sequence-derived inputs and a shared molecular scoring engine. |
| **ProteinLab-CASP Hybrid** | Adds learned pairwise geometry to the shared CASP search. | Uses distance guidance to initialize and rank candidate folds. |
| **Rosetta Abinitio** | Inserts short fragments, samples with Monte Carlo and relaxes selected structures. | Fragment libraries and staged scoring narrow the search. |
| **RosettaCM** | Finds suitable templates with HH-suite, then assembles and refines a model. | Aligned template segments constrain assembly; no match can mean no model. |
| **QUARK QE** | Uses sequence/profile-derived fragments, replica exchange, clustering and refinement. | Fragment selection and clustering reduce the candidates retained. |

The ProteinLab methods use the project’s own engines. Rosetta, RosettaCM and QUARK use separately installed native tools. **Rosetta** was used on [CASP3 targets](https://pubmed.ncbi.nlm.nih.gov/10526365/); **QUARK** was used in [CASP9 and CASP10](https://seq2fun.dcmb.med.umich.edu/QUARK/). These are historical contexts, not claims that this project entered CASP or reproduces those original configurations. SA, GA and REMC are general search methods, not specific CASP editions.

### ProteinLab-CASP

ProteinLab-CASP folds a sequence by generating and scoring continuous 3D backbone candidates. Classical mode combines fragment proposals, molecular scoring and adaptive population search. Hybrid v11 adds learned pairwise geometry and prepares it automatically when sequence search finds enough support. It uses classical fallback when learned guidance is unavailable. [Hybrid v11 source, scientific dependencies and recovery instructions](https://github.com/LuriMor/ProteinLab/tree/proteinlab-hybrid-v11-stable) · [Development roadmap](docs/PROTEINLAB_CASP_GUIDE.md)

### Energy and scoring

ProteinLab's approximate backbone score combines **steric clashes**, **Miyazawa–Jernigan contacts**, **screened electrostatics**, **torsion preferences**, **backbone hydrogen bonds** and **solvation**. Its hybrid uses a separate heavy-atom packing objective. Rosetta and QUARK use their own native scoring functions; their scores are not directly interchangeable. A lower optimization score does not prove a correct fold.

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

<p align="center"><img src="docs/assets/readme-ai-comparison-2026-12.webp" alt="ProteinLab ubiquitin prediction aligned with an AlphaFold Database reference, with RMSD, TM-score, residue agreement and confidence plots" width="100%"><br><sub>Overlay a saved prediction with its AI reference. Agreement and reference confidence appear separately; neither establishes experimental accuracy.</sub></p>

<p align="center"><img src="docs/assets/readme-optimizer-2026-12.webp" alt="ProteinLab Hybrid optimizer showing the saved ubiquitin model, execution stages, evaluation counts and objective history" width="100%"><br><sub>Inspect execution stages, evaluation counts and the saved optimization history.</sub></p>

<p align="center"><img src="docs/assets/readme-energy-exports-2026-12.webp" alt="ProteinLab energy contribution chart beside the molecular viewer, with the PDB, mmCIF and PDF export menu open" width="100%"><br><sub>Explore energy contributions and export structures or a PDF report.</sub></p>

[Mol*](https://molstar.org/) renders saved structures with rotation, zoom, residue selection, representation and color controls, plus optional backbone hydrogen bonds and disulfide bonds. Result panels show available energy, geometry, contact and comparison plots. Download available **PDB**, **mmCIF** and **PDF** reports; native runs can also provide their original PDB. [Explore the workflow](docs/PROJECT_WORKFLOW.md)

## Benchmark

Compare **all folding methods** below using the recorded experimental GDT-TS results (0–100; higher is better). The shared-target bars retain SA, GA, REMC, staged hybrid, Rosetta Abinitio, RosettaCM, QUARK QE and the ProteinLab-CASP configurations. Current **Hybrid v11 averages 84.13** on a separate three-domain CASP panel. Updated **8 December 2026**.

![All-algorithm bar comparison: SA, GA, REMC, staged hybrid, Rosetta Abinitio, RosettaCM, QUARK QE, CASP Classical, direct Hybrid v8 and fusion, with current Hybrid v11 shown on its separate CASP panel](docs/assets/benchmark-all-algorithms-2026-12.png)

The upper group uses SUMO1 and acylphosphatase: each ProteinLab target score averages three seeds before taking the two-target median. The lower group uses three CASP domains, three seeds per target and a 512-evaluation cap. The target sets and native search budgets differ. [All-method scores and settings](docs/PROTEINLAB_CASP_GUIDE.md#median-comparison-graph) · [Recorded shared-target results](docs/benchmarks/shared-target-results-v1.json)

SA, GA, REMC and the staged hybrid used a benchmark-only length override. Native engines used their own inputs and budgets; RosettaCM found no qualifying template. [Per-target scores and settings](docs/PROTEINLAB_CASP_GUIDE.md#median-comparison-graph) · [Historical run receipts](docs/benchmarks/shared-target-results-v1.json)

### CASP domains: current Hybrid and earlier baselines

| Target | Hybrid v11 | Classical v4 | Rosetta Abinitio | RosettaCM | QUARK QE |
|:---|---:|---:|---:|---:|---:|
| T1152-D1 | **78.26** | 29.89 | 33.70 | No template | 62.50 |
| T1006-D1 | **89.94** | 28.57 | 30.84 | 92.53 | Timeout |
| T0815-D1 | **84.20** | 16.91 | 21.93 | No template | Timeout |

These are the same named domains with different preparation, hardware, selection rules and search budgets—not an equal-resource ranking. Hybrid v11 uses refreshed sequence-derived guidance and CPU scoring. The T0815 reference was remapped to the same 106-site mask; its file digest differs from the historical prepared reference. QUARK’s two timeouts produced no cluster-selected model to score. This is retrospective evaluation, not blind CASP participation. [Protocol differences](docs/PROTEINLAB_CASP_GUIDE.md#current-workspace-panel) · [Native engine outcomes](docs/CASP_BENCHMARK.md#quark-run-outcomes)

### Current Hybrid v11: per-target results

![Current Hybrid v11 CASP results and separate generated-guidance and classical-fallback controls](docs/assets/benchmark-workspace-v11-2026-12.png)

The additional controls use the ordinary 2,048-evaluation budget and are outside the CASP mean. Engrailed scores **90.28**, while thioredoxin scores **41.90**, showing that generated guidance does not ensure the correct topology. The chart states each control’s seed count. [Scores, receipts and masks](docs/benchmarks/readme-results-2026-12-08.json) · [Methods and evidence](docs/PROTEINLAB_CASP_GUIDE.md#current-workspace-panel)

Three longer guided controls at the same budget scored **64.95** (97 residues), **22.60** (125 residues) and **32.42** (128 residues), with one seed per target. The 128-residue model completed through the Fold button and rendered in Mol*. All three warm runs reproduced their cold PDBs byte for byte. [Length-boundary results](https://github.com/LuriMor/ProteinLab/blob/codex/hybrid-production/docs/PROTEINLAB_CASP_APP_GUIDANCE.md#workspace-sequence-length-boundary)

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

Open **[localhost:5174](http://127.0.0.1:5174)**. Use `.venv/bin/python scripts/dev.py status` or `stop` to manage the local services. The MJ installer fetches and verifies separately licensed scientific data; without it, dependent ProteinLab solvers stay unavailable.

### Native engines and data

Rosetta, RosettaCM and QUARK require external engines and scientific datasets that are too large to include in this repository. A **Google Drive download and installation guide will be published here** when available. Native-engine setup currently requires additional configuration and is not yet a portable, one-step install.

<!-- Add the Google Drive download link here when it is published. -->

Small attributed scientific reference assets are included. Third-party software and data retain their own licenses; a project license has not yet been selected.

For a separate Linux storage directory, set `PROTEINLAB_SCIENTIFIC_ROOT` to its absolute path in `.env` before starting the managed services. The restore guide includes the directory layout, pinned sources, and verification commands. [Scientific restore](docs/SCIENTIFIC_RESTORE.md)

## Under the hood

**React + TypeScript** provide the sequence editor and Mol* viewer. The **FastAPI** backend validates inputs and serves projects, runs and saved structures; a local worker runs the selected engine. The frontend fetches the sequence, progress, structures and metrics from the API, and the viewer renders the actual saved coordinates.

**PostgreSQL** stores `entries` (projects and sequences), `algorithms` / `algorithm_versions`, `runs` / `run_results`, `artifacts`, and cached `reference_predictions` / `reference_artifacts`. Alembic manages schema changes. Local credentials and database files stay outside Git. Some research scripts require locally maintained benchmark protocols that are not included in the repository.
