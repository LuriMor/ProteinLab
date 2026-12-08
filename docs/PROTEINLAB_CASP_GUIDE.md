# ProteinLab-CASP algorithm and benchmark guide

ProteinLab-CASP is ProteinLab’s continuous 3D backbone folding engine. It provides selectable Classical and Hybrid methods through the same application workflow. The current Hybrid v11 workspace panel is recorded below alongside separately labeled historical prepared-input experiments.

## How the algorithm works

1. The engine validates the sequence and prepares residue-aware fragment and secondary-structure inputs. A multiple sequence alignment can contribute sequence-profile information when available.
2. Multiple trajectories propose backbone torsion changes and fragment moves. Backbone coordinates are reconstructed with fixed geometry, and candidates are evaluated for steric clashes, residue contacts, electrostatics, torsion preferences and hydrogen bonds. Adaptive proposals and a bounded candidate archive support exploration.
3. Classical runs use sequence-derived information. Hybrid runs can use a learned pairwise geometry packet for distance-guided initialization and archive ranking. Both share the folding and scoring engine.
4. The selected candidate is exported for visualization and analysis. Optional atomic reconstruction and refinement have separate geometry and steric checks and may be unavailable for a particular run.

The approximate objective is a reduced score. A lower score describes the search objective and does not establish experimental accuracy. Experimental comparisons use the same residue correspondence and independently calculated structural metrics. [Engine entry point](../src/proteinlab/engine/casp/search.py) · [Structural accuracy experiments](PROTEINLAB_CASP_ACCURACY.md)

### Research inputs

A screened fragment-metric packet can provide distances, weights, independent donor counts and local handedness for an exact query. The bootstrap embeds these statistics, constructs peptide planes and fits a fixed-valence backbone before the ordinary fold continuation. This is a Python research input and requires separately prepared, screened donor banks.

The experimental Hybrid fusion helper combines local donor statistics with calibrated learned nonlocal distance distributions. The learned input contains pair geometry probabilities. Its 20-mer results below used an optional conformation-dependent library for peptide-plane ranking. These historical prepared-input configurations are distinct from current automatic Hybrid v11 preparation and its classical fallback. [Packet preparation](../src/proteinlab/research/quark_fragment_metric.py) · [Hybrid fusion](../src/proteinlab/research/nonlocal_fragment_fusion.py) · [Detailed methodology](PROTEINLAB_CASP_ACCURACY.md#local-donor-geometry-and-learned-nonlocal-distances)

## Development roadmap

The development recorded in this repository followed these steps.

- Establish chemical geometry, reduced molecular scores, shared solver contracts and the original SA, GA, REMC and staged hybrid methods.
- Add ProteinLab-CASP population search, fragment proposals, adaptive sampling, CPU/CUDA scoring and retrospective accuracy checks.
- Investigate evolutionary profiles, contact prediction, donor screening, fragment-distance metrics and fixed-valence reconstruction. Preserve unfavorable results as well as improvements.
- Add learned pair geometry to the shared CASP engine and evaluate distance-guided initialization and selection. Continue research on combining local donor geometry with nonlocal learned distributions.
- Compare exact experimental masks with installed Rosetta and QUARK, independently validate structures, and measure selected accuracy and computational cost.

Current work remains focused on stronger Classical tertiary structure generation and broader Hybrid transfer. Full equal-resource, end-to-end evaluation across more targets and a comprehensive comparison of every selectable algorithm remain open. [Detailed experiment history](PROTEINLAB_CASP_ACCURACY.md) · [Retrospective CASP panel](PROTEINLAB_CASP_BENCHMARK.md)

## Benchmark results

GDT-TS is reported on a 0–100 scale using fixed Cα correspondence to the listed experimental mask. These are retrospective local experiments, not official CASP submissions. ProteinLab research runs below used three seeds and 512 charged evaluations per fold. Rosetta and QUARK used their own inputs and native search budgets. The table compares structural agreement on the same masks and does not measure equal-budget speed.

| Experimental target and mask | ProteinLab-CASP research input | Local Rosetta Abinitio | Local QUARK QE |
| --- | ---: | ---: | ---: |
| Ubiquitin 1UBQ A1–76 | 61.18, Classical 10-mer packet | 34.54 | No exact-mask result |
| Villin 1VII A42–76 | 53.57, Classical 10-mer packet | 45.71 | 72.86 |
| SUMO1 1A5R A20–97 | 65.06, Hybrid 20-mer fusion with CDL | 29.81 | 63.78 |
| Acylphosphatase 1APS A1–98 | 65.82, Hybrid 20-mer fusion with CDL | 26.02 | 53.32 |

The selectable direct Hybrid v8 scored 64.10 on SUMO1 and 68.20 on acylphosphatase under the matched three-seed, 512-evaluation protocol. Local QUARK used one 500-cycle run for villin and one 20-cycle run for each of the other two targets. Local Rosetta used one seed and three decoys on the SUMO1 and acylphosphatase controls. Preparation, hardware and total work differ. [Classical comparison](PROTEINLAB_CASP_ACCURACY.md#compact-donor-metric-and-the-ordinary-fold-entry-point) · [Hybrid comparison](PROTEINLAB_CASP_ACCURACY.md#local-donor-geometry-and-learned-nonlocal-distances)

The 20-mer SUMO1 Classical packet reached 63.78 GDT-TS in three CUDA seeds. The same screened donor-only acylphosphatase raw trace scored 37.50 and stopped before the Classical fixed-valence transfer. A separate villin Hybrid fusion raw trace scored 52.14 and missed its transfer gate. Raw Cα traces are intermediate research measurements and are not completed fixed-valence fold results. [Screened fragments](PROTEINLAB_CASP_ACCURACY.md#screened-20-residue-donor-fragments) · [Villin fusion transfer](PROTEINLAB_CASP_ACCURACY.md#local-donor-geometry-and-learned-nonlocal-distances)

The original sequence-only Classical retrospective hold-out panel averaged 21.82 selected GDT-TS over two targets and three seeds under the earlier frozen configuration. Later variants improved particular controls. These small panels and unknown learned-model training overlap do not establish generalization to unseen proteins. [Original panel and device comparison](PROTEINLAB_CASP_BENCHMARK.md#structural-accuracy)

## Runtime, validation and limits

The Hybrid fusion CUDA runs used eight trajectories. Median fold times after prepared inputs were 3.59 seconds for acylphosphatase and 2.10 seconds for SUMO1. Preparing the fused packet from existing inputs took 11.30 and 7.65 seconds on one CPU core. These measurements exclude original donor-bank generation and learned inference, so they are not full sequence-to-result timings. Independent fixed-geometry and hard-steric checks passed all 300 exported backbones across the two targets and both plane policies. [Work accounting and validation](PROTEINLAB_CASP_ACCURACY.md#local-donor-geometry-and-learned-nonlocal-distances)

CPU and CUDA performance depends on workload. The earlier matched panel showed ratios in both directions, and small scoring batches were faster on CPU on the measured host. Dense pair scoring and stored pairwise metrics have quadratic worst-case space or work in sequence length. Screening, alignment generation, fragment preparation, atomic refinement and native-engine setup contribute additional costs. [Device comparison](PROTEINLAB_CASP_BENCHMARK.md#device-comparison) · [Fragment metric costs](PROTEINLAB_CASP_ACCURACY.md#fragment-metric-costs)

The interrupted ubiquitin width-10 fusion was reproduced at 80.26 raw GDT-TS and 79.93 after fixed-valence folding, below its advancement gate. A separately screened width-20 bank advanced to three fixed-valence CUDA folds at 512 calls each. Those folds averaged 89.14 GDT-TS with fusion, 65.46 with the same width-20 donor input alone and 85.86 with direct learned-distance Hybrid. The width-20 result is a prepared-input research control awaiting prospective transfer. [Recovery, source pins and independent assessment](PROTEINLAB_CASP_NEXT.md#ubiquitin-recovery-and-fixed-valence-follow-up)

## Further records

- [Native Rosetta, RosettaCM and QUARK CASP benchmark](CASP_BENCHMARK.md)
- [Trp-cage, villin and GB1 native controls](../codex/logs/scientific-folding/native-classical-integration.md)
- [Scientific resource inventory](PROTEINLAB_CASP_RESOURCES.md)
- [Complete accuracy and ablation history](PROTEINLAB_CASP_ACCURACY.md)

## Algorithm comparison sources

The compact README chart contains only method names, bars and reported GDT-TS scores. It is an overview of different benchmark sets and summary statistics, not a controlled leaderboard. Classical v4 is the currently installed Classical release; Hybrid is v11. Older Hybrid v8 and fusion variants are omitted from the compact chart. No Classical v11 is registered or assigned a score.

![Compact algorithm comparison](assets/benchmark-algorithms-compact-2026-12.png)

| Rows | Score summary | Target set | Source |
| --- | --- | --- | --- |
| SA, GA, REMC, staged hybrid, Rosetta, RosettaCM, QUARK and Classical v4 | Two-target median; ProteinLab target scores average three seeds | SUMO1 and acylphosphatase | [Scored runs and settings](benchmarks/shared-target-results-v1.json) |
| Hybrid v11 | Three-target mean, 84.13; three seeds per target | T1152-D1, T1006-D1, T0815-D1 | [Per-seed results](benchmarks/readme-results-2026-12-08.json) |
| AlphaFold 1 · CASP13 FM | Reported median GDT-TS, 58.90 | CASP13 free-modeling domains | [IUCr account](https://journals.iucr.org/d/issues/2021/08/00/rr5212/) |
| AlphaFold 2 · CASP14 | Published median domain GDT-TS, 92.40 | CASP14 domains | [Jumper et al., Applying and improving AlphaFold at CASP14](https://pubmed.ncbi.nlm.nih.gov/34599769/) |
| AlphaFold 3 · CASP16 | Published mean top-ranked domain GDT-TS, 87.10 | CASP16 AF3-server versus AlphaFold2 comparison | [Elofsson, AlphaFold3 at CASP16, section 3.1.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12750027/) |

The AlphaFold 3 paper uses domains predicted by both methods for each pairwise comparison. Its 87.10 mean is not the same statistic or cohort as AlphaFold 2’s CASP14 median, so their bar lengths do not establish that AlphaFold 2 is better. None of the AlphaFold rows is a local ProteinLab run. RosettaCM’s no-model outcome is not a numeric zero. The historical native-model inputs, hardware and search budgets differ from ProteinLab’s runs.

[Machine-readable chart values and source definitions](benchmarks/algorithm-comparison-2026-12.json). Regenerate with `python scripts/render_readme_benchmarks.py` using optional Matplotlib.

## Current workspace panel

Updated 8 December 2026. The managed workspace’s Hybrid v11 guided panel averages **84.13 GDT-TS** across T1152-D1, T1006-D1 and T0815-D1. Nine API runs used seeds 164297–164299, eight trajectories, CPU scoring, a 512-evaluation cap and a 120-second ceiling. All passed backbone validation. Saved prediction hashes and independent score receipts were checked for this publication; no new folding experiments were run.

![Current Hybrid v11 CASP panel and separate generated-guidance and classical-fallback controls](assets/benchmark-workspace-v11-2026-12.png)

| Target | Mode | Cα sites | Seeds | Evaluation cap | Mean GDT-TS | Mean Cα RMSD Å |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T1152-D1 | Learned guidance | 46 | 3 | 512 | 78.26 | 1.798 |
| T1006-D1 | Learned guidance | 77 | 3 | 512 | 89.94 | 1.388 |
| T0815-D1 | Learned guidance | 106 | 3 | 512 | 84.20 | 2.170 |
| Engrailed · 1ENH | Generated guidance | 54 | 1 | 2,048 | 90.28 | 1.452 |
| Thioredoxin · 1XOB | Generated guidance | 108 | 1 | 2,048 | 41.90 | 10.873 |
| Chignolin · 1UAO | Classical fallback | 10 | 3 | 2,048 | 69.17 | 3.696 |
| CLN025 · 2RVD | Classical fallback | 10 | 3 | 2,048 | 71.67 | 3.345 |
| Trpzip2 · 1LE1 | Classical fallback | 12 | 3 | 2,048 | 55.56 | 5.344 |
| Top7 · 1QYS | Classical fallback | 92 | 1 | 2,048 | 23.10 | 18.089 |

Experimental coordinates were read after the selected PDBs were exported. Independent TM-score measurements use fixed Cα correspondence. The three guided seeds returned identical PDBs within each target, so repeated seeds do not establish broad robustness. Additional controls use the 2,048-evaluation default and a 120-second ceiling; cold/warm cache replays are not counted as independent seeds. Engrailed, thioredoxin and Top7 have only one measured seed each. Peptide values average three seeds. The Trpzip2 mask excludes its noncanonical amide cap. Top7 uses the 92 observed sites, author residues 3–94 with MSE represented as methionine. Thioredoxin uses experimental NMR model 1.

Guided preparation uses sequence-derived trRosetta distributions, not AI reference coordinates. T1006-D1 uses the refreshed UniRef alignment; T0815-D1 uses the regenerated guide. The v3 manifest is pinned by SHA-256 in the machine-readable record. The T0815 scoring reference was remapped to the same 106-site mask, with a different file hash from the historical prepared reference. Historical Classical v4 and native-engine results have different input preparation, scoring devices, selection rules and search budgets. Their same-domain scores are context, not an equal-resource ranking. QUARK T1006/T0815 reached their wall limits without a cluster-selected model. The earlier v6 mean of 66.34 and initial v11 mean of 56.13 describe different input/backend configurations, not a controlled speed or algorithm comparison.

[Machine-readable scores, per-seed measurements and hashes](benchmarks/readme-results-2026-12-08.json) · [Guided run receipts and independent assessment](https://drive.google.com/file/d/1ebwyIGCAqWD_qOqLg6C1zQ40AoCVKFL3/view) · [Engrailed and Top7 evidence](https://drive.google.com/file/d/1ppAv_MbfGKz_HjbCjRsQJDr9PMPIF7rT/view) · [Thioredoxin evidence](https://drive.google.com/file/d/18Agvr2OpwU4cXvFtdfgUhsI-hMs7tpvT/view) · [Classical v4 baseline](PROTEINLAB_CASP_ACCURACY.md#compacting-local-moves-in-classical-v4) · [Native outcomes](CASP_BENCHMARK.md#quark-run-outcomes)

With optional Matplotlib installed, regenerate the README charts with `python scripts/render_readme_benchmarks.py`. It reads the current score record and the preserved historical shared-target JSON; chart packages are not application runtime dependencies.

Three longer guided controls at the same budget scored **64.95** (97 residues), **22.60** (125 residues) and **32.42** (128 residues), with one seed per target. The 128-residue model completed through the Fold button and rendered in Mol*. All three warm runs reproduced their cold PDBs byte for byte. [Length-boundary results](https://github.com/LuriMor/ProteinLab/blob/codex/hybrid-production/docs/PROTEINLAB_CASP_APP_GUIDANCE.md#workspace-sequence-length-boundary)

## Median comparison graph

The shared-target rows of the compact README comparison show selected-model GDT-TS on SUMO1 1A5R A20–97 and acylphosphatase 1APS A1–98. Every numeric bar is the median of the two target scores. Each ProteinLab target score is the mean of three seeds. Experimental model 1 and fixed Cα correspondence were used for both masks. [SUMO1 structure](https://www.rcsb.org/structure/1A5R) · [Acylphosphatase structure](https://www.rcsb.org/structure/1APS)

| Method | SUMO1 | Acylphosphatase | Median GDT-TS |
| --- | ---: | ---: | ---: |
| Simulated annealing (SA) | 14.21 | 12.16 | 13.18 |
| Genetic algorithm (GA) | 13.99 | 11.90 | 12.95 |
| Replica exchange (REMC) | 13.89 | 12.50 | 13.19 |
| Staged hybrid (GA → REMC → SA) | 13.78 | 12.07 | 12.93 |
| Rosetta Abinitio | 29.81 | 26.02 | 27.92 |
| RosettaCM | No model | No model | — |
| QUARK QE | 63.78 | 53.32 | 58.55 |
| ProteinLab-CASP Classical · profile | 22.01 | 17.18 | 19.60 |
| ProteinLab-CASP Hybrid · direct v8 | 64.10 | 68.20 | 66.15 |
| ProteinLab-CASP Hybrid · fusion | 65.06 | 65.82 | 65.44 |

The SA, GA, REMC and GA → REMC → SA runs used the installed methods' defaults and sequence alone. The CPU benchmark used seeds 164297–164299, four concurrent single-threaded workers, 512 evaluations per run and a 120-second cap. The harness raised the registry, molecular evaluator and atomic packing length limits from 64 to 98 within the benchmark process. The staged hybrid used 153 GA, 153 REMC, 103 SA and 103 packing evaluations per run. Its GDT-TS measures the selected backbone.

RosettaCM 3.15 ran HHsearch 3.3.0 against the pinned seven-chain `rcsb-small-domain-demo-v1` library. The installed gates were at least 90% hit probability, at most 0.01 E-value and at least 65% query coverage. Both searches ended with `no_template_match` before modeling. Each would have allowed three decoys and up to three qualifying templates.

ProteinLab prediction PDBs and result receipts were sealed before reading the experimental coordinates. All new scores used the pinned TM-score executable after checking the full sequence and Cα residue mask. Rosetta Abinitio and QUARK report single selected endpoints, and the CASP configurations include profile or learned preparation. The two-target medians compare structural agreement under these specific conditions. [Machine-readable scores and run receipts](benchmarks/shared-target-results-v1.json)

![Historical shared-target method medians](assets/benchmark-methods-2026-12.png)

These scores are unchanged historical results, not measurements of current v11 on these two masks. Regenerate the current, historical and all-algorithm README charts with `python scripts/render_readme_benchmarks.py` using Matplotlib. The original `render_benchmark_medians.py` remains available for historical assets.
