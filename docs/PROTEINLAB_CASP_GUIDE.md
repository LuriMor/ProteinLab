# ProteinLab-CASP algorithm and benchmark guide

ProteinLab-CASP is ProteinLab’s continuous 3D backbone folding engine. It provides selectable Classical and Hybrid methods through the same application workflow. The research results below use explicit prepared inputs and are identified separately from the app’s selectable defaults.

## How the algorithm works

1. The engine validates the sequence and prepares residue-aware fragment and secondary-structure inputs. A multiple sequence alignment can contribute sequence-profile information when available.
2. Multiple trajectories propose backbone torsion changes and fragment moves. Backbone coordinates are reconstructed with fixed geometry, and candidates are evaluated for steric clashes, residue contacts, electrostatics, torsion preferences and hydrogen bonds. Adaptive proposals and a bounded candidate archive support exploration.
3. Classical runs use sequence-derived information. Hybrid runs can use a learned pairwise geometry packet for distance-guided initialization and archive ranking. Both share the folding and scoring engine.
4. The selected candidate is exported for visualization and analysis. Optional atomic reconstruction and refinement have separate geometry and steric checks and may be unavailable for a particular run.

The approximate objective is a reduced score. A lower score describes the search objective and does not establish experimental accuracy. Experimental comparisons use the same residue correspondence and independently calculated structural metrics. [Engine entry point](../src/proteinlab/engine/casp/search.py) · [Structural accuracy experiments](PROTEINLAB_CASP_ACCURACY.md)

### Research inputs

A screened fragment-metric packet can provide distances, weights, independent donor counts and local handedness for an exact query. The bootstrap embeds these statistics, constructs peptide planes and fits a fixed-valence backbone before the ordinary fold continuation. This is a Python research input and requires separately prepared, screened donor banks.

The experimental Hybrid fusion helper combines local donor statistics with calibrated learned nonlocal distance distributions. The learned input contains pair geometry probabilities. Its 20-mer results below used an optional conformation-dependent library for peptide-plane ranking. These prepared-input configurations are distinct from selecting the default Classical v4 or Hybrid v8 in the app. [Packet preparation](../src/proteinlab/research/quark_fragment_metric.py) · [Hybrid fusion](../src/proteinlab/research/nonlocal_fragment_fusion.py) · [Detailed methodology](PROTEINLAB_CASP_ACCURACY.md#local-donor-geometry-and-learned-nonlocal-distances)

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

## Benchmark overview image

The overview combines the exact native-mask results above with the historical CASP target panel. A dash means the protocol has no selected-model measurement for that cell.

![Per-target GDT-TS on native controls and historical CASP domains, with separate published AlphaFold reference results](assets/benchmark-overview.png)

The Classical donor row uses decamers for ubiquitin and villin and 20-mers for SUMO1. Each cell identifies an experimental configuration rather than a single uniform predictor. The separate CASP panel uses Classical v4 selected means from the compact-move experiment and original local native-engine results. RosettaCM admitted a template on T1006, while its other two searches returned no model. QUARK has a recorded selected CASP endpoint on T1152 in this summary. [Classical v4 comparison](PROTEINLAB_CASP_ACCURACY.md#compacting-local-moves-in-classical-v4) · [Native CASP results](CASP_BENCHMARK.md)

AlphaFold 1 appears as the published CASP13 first-place A7D entry. AlphaFold 2 appears with its published CASP14 median domain GDT-TS of 92.4. These references use different target cohorts and selection protocols from the local experiments. No AlphaFold local run or relative improvement over AlphaFold is inferred from the figure. [DeepMind CASP13 and CASP14 account](https://deepmind.google/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/) · [AlphaFold CASP14 paper](https://doi.org/10.1002/prot.26257)

The landing page shows AlphaFold 1 at 58.90 GDT-TS, the median of A7D's model 1 results on 43 scored CASP13 free-modeling and FM/TBM domains. The AlphaFold 2 bar uses its published overall CASP14 median of 92.40. [CASP13 A7D model 1 scores](https://predictioncenter.org/casp13/results.cgi?view=tb_results&model=1&tb_group=142)

Regenerate the PNG using Python with Matplotlib and NumPy installed, then run `python scripts/render_benchmark_overview.py`. The script contains the plotted data and points readers to the source tables. The optional chart packages are separate from application runtime dependencies.

## Median comparison graph

The README chart shows selected-model GDT-TS on SUMO1 1A5R A20–97 and acylphosphatase 1APS A1–98. Every numeric bar is the median of the two target scores. Each ProteinLab target score is the mean of three seeds. Experimental model 1 and fixed Cα correspondence were used for both masks. [SUMO1 structure](https://www.rcsb.org/structure/1A5R) · [Acylphosphatase structure](https://www.rcsb.org/structure/1APS)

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

Regenerate the horizontal chart with `python scripts/render_benchmark_medians.py` using Matplotlib.
