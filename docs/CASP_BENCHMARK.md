# ProteinLab CASP benchmark

This is a retrospective evaluation of local implementations. The method uses CASP sequences and published assessment boundaries, with experimental coordinates reserved for scoring. The original preliminary controls on Trp-cage, Villin, Chignolin and GB1 are recorded separately. [Native experimental controls](../codex/logs/scientific-folding/native-classical-integration.md)

## Protocol

Record the submitted target sequence, assessed residue range, experimental source and checksum, challenge release dates, and the library and executable identities. Freeze the query, seed, search settings, wall limit and donor policies before modeling. Only query data and sealed prechallenge experimental templates may enter folding. Exclude the experimental target from the fragment and template libraries. For QUARK, record the original benchmark mode's sequence-identity exclusions and distinguish exact donor checks from limits on establishing the age of every bundled donor.

Select models through each engine's original ranking procedure before examining experimental agreement. Use the shared fixed-correspondence Cα superposition, US-align TM-score and independent TM-score tool for GDT-TS. Report residue coverage, complete-backbone validity and heavy-atom intersections. If the original PDB omits a heavy atom, list the omitted site and audit only pairs whose coordinates are both observed, using the complete covalent graph. Any separately evaluated AlphaFold structure measures prediction agreement. Preserve score units inside each engine.

Record each run's wall and CPU time and measured process-tree memory, with preprocessing, native sampling, candidate selection and refinement broken out where the programs expose them. Use a common wall ceiling and disclose native budgets, timeouts, failed template searches and process concurrency. Candidate counts and convergence traces describe the work each method reports. Their meanings differ across engines. A smaller set of admitted candidates can reduce the search without providing a measurable percentage of the continuous conformational space.

### Frozen classical panel

| CASP target | Input length | Experimental reference | Template-library candidate |
| --- | ---: | --- | --- |
| T1152-D1 | 46 | 7R1L A1–46, LysM domain | 1E0G A, released 2000-06-21 |
| T1006-D1 | 77 | 6QEK A1–77, MamM C-terminal domain | 3W5X A, released 2014-04-16 |
| T0815-D1 | 106 | 4U13 A1–106, SnoaL-like domain | 1TUH A and 3GZR B, released 2004-07-06 and 2009-04-21 |

T1152 and T1006 use the official domain boundaries on the released sequences. T0815 uses the full released sequence. Its experimental backbone reference preserves the coordinates of MSE1 and MSE9 and maps their residue names to methionine. This panel covers three lengths and mixed α/β topologies. It cannot establish general length scaling or performance across fold classes. [CASP15 T1152](https://predictioncenter.org/casp15/target.cgi?id=109&view=all) · [CASP13 domains](https://predictioncenter.org/casp13/domains_summary.cgi) · [CASP11 sequences](https://predictioncenter.org/download_area/CASP11/sequences/casp11.seq.txt)

Each run uses seed `164297` and a 21,600-second wall ceiling, with two-second process-tree memory sampling. Runs overlap on the same 20-logical-CPU host. Under the pinned ProteinLab profiles, Rosetta Abinitio retains 10 decoys and cycle multiplier 10, RosettaCM retains 3 decoys and admits up to 3 templates, and original QUARK QE runs five independent searches at 500 REMC cycles before refining the primary cluster. The shared ceiling gives each job the same upper bound on wall time. The native settings and concurrent CPU load differ, so use CPU time and stage records alongside wall time.

HH-suite searches the same four pinned single-chain profiles for every target. All four template entries were public before the earliest target cutoff. The set was assembled retrospectively, in part from CASP assessors' template lists, and is enriched for potential homologs. This measures a restricted local search and the following assembly stages. The small library and single-sequence query profiles limit remote-homology sensitivity. The benchmark retains no-match outcomes at the same production probability, E-value and coverage thresholds. [CASP13 T1006 template assessment](https://predictioncenter.org/casp13/mdplot.cgi?target=T1006-D1) · [CASP11 T0815 template assessment](https://predictioncenter.org/casp11/mdplot.cgi?target=T0815-D1)

The Rosetta fragment picker receives the experimental PDB identifiers as exclusions and uses the pinned July 2011 VALL file. Its local FASTA-only policy follows the bounded fragment-picker example, scoring candidates with `RamaScore` and PSIPRED `SecondarySimilarity`. It retains up to 200 candidates per query position at each of lengths 3 and 9. For QUARK, the compiled library scan matched its 29,156 donor sequences to the supplied sequence files. It found no complete panel sequence or direct experimental PDB identifier in the compiled donor list. Original QUARK benchmark mode still applies its 30% sequence-identity exclusion before fragment picking. The age of every QUARK fragment donor has not been established, so these later local resources cannot reproduce all historical CASP conditions. No target-specific AI structure is loaded during folding. [Rosetta bounded picker](/home/tai/code/proteinLab/src/proteinlab/engine/rosetta_native.py:185)

The fold command reads the sealed run settings. A separate score command verifies both experimental and model checksums, then reads the coordinates after prediction. The dataset receipt, protocol, stage histories, logs and resource samples are on the guarded E: volume.

- [Benchmark runner](../scripts/benchmark_casp.py)
- [Frozen protocol](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/protocol.json), SHA-256 `5e1dd45a36800f642adc93964b3271c2b648ee176029ab3120fe7637608570de`
- [Benchmark launch receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/launch.json)
- [Input provenance](/mnt/proteinlab-ssd/.local/evidence/casp-panel-prep-v1/downloads.json) and [compiled donor scan](/mnt/proteinlab-ssd/.local/evidence/casp-panel-prep-v1/selection.json)
- [Source pins for rebuilding the HH-suite library](/mnt/proteinlab-ssd/.local/evidence/casp-panel-prep-v1/template-set.json), with the `--template-set` option of [prepare_library.py](../backend/engines/rosettacm/prepare_library.py)

To reproduce one cell, write it to a fresh E: directory. Run `score` only after the selected prediction has been retained.

```bash
casp_protocol=/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/protocol.json
casp_replay=/mnt/proteinlab-ssd/.local/evidence/casp-replay/T1006-D1-rosetta-cm
.venv/bin/python scripts/benchmark_casp.py fold \
    --protocol "$casp_protocol" --target T1006-D1 --engine rosetta-cm \
    --seed 164297 --wall-seconds 21600 --sample-seconds 2 --output "$casp_replay"
.venv/bin/python scripts/benchmark_casp.py score \
    --protocol "$casp_protocol" --target T1006-D1 --run "$casp_replay" \
    --reference /mnt/proteinlab-ssd/.local/evidence/casp-panel-prep-v1/experimental-references/6QEK.pdb
```

### RosettaCM template search

| Target | Top HHsearch hit | Hit probability | E-value | Aligned residues | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| T1152-D1 | 1E0G A | 85.99% | 2.1 × 10⁻⁵ | 42/46 | Below the 90% probability threshold |
| T1006-D1 | 3W5X A | 97.56% | 1.8 × 10⁻¹¹ | 72/77 | Passed template selection |
| T0815-D1 | 3GZR B | 3.07% | 0.058 | 26/106 | Below the probability and 65% coverage thresholds, and above the 0.01 E-value threshold |

The two rejected searches returned no structures. The T1152 and T0815 runs ended after 2.01 and 4.02 seconds, respectively, including worker startup and sampling. Those runs yielded one and two memory samples, which are too sparse to characterize memory use during HHsearch. [T1152 HHsearch report](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/rosetta-cm/work/search.hhr) · [T1006 HHsearch report](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta-cm/work/search.hhr) · [T0815 HHsearch report](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/rosetta-cm/work/search.hhr)

### QUARK benchmark donor filtering

The native 30% homology step finished before fragment selection for all three targets. Of the 29,079 distinct chain identifiers in the 29,156 compiled library entries, it excluded 15,549 for T1152-D1 (53.47%), 9,875 for T1006-D1 (33.96%) and 8,364 for T0815-D1 (28.76%). These are fractions of donor identifiers and quantify the benchmark's template exclusion step. Fragment windows and conformational proposals have separate counts. [T1152 exclusions](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/work/bhomolisti.txt) · [T1006 exclusions](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/quark/work/bhomolisti.txt) · [T0815 exclusions](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/quark/work/bhomolisti.txt)

QUARK entered replica exchange after 26.0, 71.4 and 117.0 minutes of preprocessing, respectively. This interval includes the profile search, secondary structure prediction, benchmark homology filtering and fragment preparation. Overlapping processes and target-dependent donor exclusions contribute to the observed runtimes. [T1152 stage log](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/stages.jsonl) · [T1006 stage log](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/quark/stages.jsonl) · [T0815 stage log](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/quark/stages.jsonl)

On T1152-D1 all five independent QUARK searches completed cycles 0–499 with 40 replicas and the native 203-sweep setting. The five terminal minimum energies ranged from −160.813 to −155.137 in the QE scoring function. SPICKER admitted 20,200 of the 25,000 structures retained across 50 traces and identified ten clusters. It selected frame 250 from `rep35.tra3E` as the primary cluster representative. The terminal minima and cluster membership record search behavior. Establishing convergence would require additional runs or trajectory analysis. [Native REMC log](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/work/out1E.d) · [SPICKER result](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/work/rst.dat)

On T1152-D1, QUARK's selected model reached 0.52978 TM and 62.50 GDT-TS, compared with 0.21967 TM and 33.70 GDT-TS for Rosetta Abinitio. QUARK spent 109.34 minutes in replica exchange and 32.40 minutes in clustering and refinement. The complete run took 167.91 minutes, versus 25.69 minutes for Abinitio under its own native sampling settings. [QUARK run receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/result.json) · [Abinitio run receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/rosetta/result.json)

### QUARK run outcomes

**T1152-D1** completed and was scored against its experimental reference. The heavy-atom audit found 0 hard intersections in 64,249 observed pairs. The native PDB omitted OXT at residue 46. [Run receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/result.json) · [Experimental comparison](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/quark/experimental-metrics.json)

T1006-D1 and T0815-D1 reached the 21,600-second QUARK wall ceiling during replica exchange. The supervisor recorded final wall times of 21,604.66 s and 21,604.00 s. Neither job produced a cluster-selected model eligible for experimental scoring. [T1006 terminal receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/quark/result.json) · [T0815 terminal receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/quark/result.json)

### Scored predictions

| Target | Engine | Cα coverage | TM-score | GDT-TS | Cα RMSD (Å) | Wall (s) | CPU (s) | Peak RSS / PSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1152-D1 | Rosetta Abinitio | 46/46 | 0.21967 | 33.70 | 8.419 | 1,541.19 | 1,668.90 | 3.08 / 2.97 |
| T1152-D1 | QUARK QE | 46/46 | 0.52978 | 62.50 | 7.364 | 10,074.53 | 38,587.46 | 4.78 / 4.71 |
| T1006-D1 | Rosetta Abinitio | 77/77 | 0.25727 | 30.84 | 16.823 | 2,860.37 | 3,122.27 | 3.10 / 3.00 |
| T1006-D1 | RosettaCM | 77/77 | 0.90368 | 92.53 | 1.415 | 1,216.57 | 1,321.89 | 3.10 / 3.00 |
| T0815-D1 | Rosetta Abinitio | 106/106 | 0.20504 | 21.93 | 15.766 | 5,228.22 | 5,711.79 | 3.12 / 3.01 |

The T1152-D1 Rosetta Abinitio run retained 10 decoys. Rosetta logged 3,400,440 fragment-move trials across those trajectories. Fragment picking took 280.69 s and folding and relaxation took 1,257.31 s. The selected model has 44 favored Ramachandran observations and no hard intersections among 64,607 eligible heavy-atom pairs, with low agreement against the experimental fold. The fragment trial count excludes all-atom refinement calls. [Run and resource receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/rosetta/result.json) · [Experimental comparison](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/rosetta/experimental-metrics.json)

The T1006-D1 RosettaCM model used one 72-residue template alignment and ranked first of three native decoys. It has 75 favored Ramachandran observations and zero hard intersections across 182,135 eligible heavy-atom pairs. Native fragment picking took 440.77 s, and assembly and refinement took 767.09 s. HHsearch took 0.77 s on the four-profile dataset. This is a template-supported result under the documented retrospective protocol. [Run and resource receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta-cm/result.json) · [Experimental comparison](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta-cm/experimental-metrics.json)

T1006-D1 Abinitio logged 3,384,729 fragment trials and retained 10 decoys. Fragment picking took 444.69 s and folding and relaxation took 2,411.65 s. Although all 77 Cα sites could be mapped and the model had no hard intersections among 182,135 eligible heavy-atom pairs, its global agreement was low. This target illustrates the value of a supported homolog under the fixed local template protocol. The observed elapsed times include different native decoy budgets. [Run and resource receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta/result.json) · [Experimental comparison](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta/experimental-metrics.json)

On T0815-D1 Abinitio logged 3,084,303 fragment trials and retained 10 decoys. Fragment picking took 592.74 s and folding and relaxation took 4,631.04 s. The selected model has 103 favored and one allowed Ramachandran observation and no hard intersections among 327,664 eligible heavy-atom pairs. [Run and resource receipt](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/rosetta/result.json) · [Experimental comparison](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/rosetta/experimental-metrics.json)

Post-selection scoring puts the best retained Abinitio decoys at 0.24353, 0.27082 and 0.29467 TM for T1152-D1, T1006-D1 and T0815-D1, respectively. For T0815-D1 the native-energy winner was lower by 0.08963 TM. Even the best retained fold on each target had low agreement. RosettaCM's native-energy winner also had the highest experimental TM among its three T1006-D1 decoys. The maxima diagnose the retained sampling and ranking after the run, with experimental metrics excluded from native model selection. [T1152 Abinitio decoys](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/rosetta/decoy-agreement.json) · [T1006 Abinitio decoys](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta/decoy-agreement.json) · [T0815 Abinitio decoys](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/rosetta/decoy-agreement.json) · [T1006 RosettaCM decoys](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta-cm/decoy-agreement.json)

Across the three Abinitio runs, length increased from 46 to 106 residues (2.30×), wall time increased 3.39×, and folding and relaxation time increased 3.68×. Peak PSS remained 2.97–3.01 GiB and occurred during fragment picking on all three runs. The decoy cap was fixed and the observed number of fragment trials varied. The results describe these particular sequences on this host. They cannot isolate length from sequence, fold topology or concurrent CPU contention. [T1152 resource trace](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1152-D1/rosetta/resources.jsonl) · [T1006 resource trace](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T1006-D1/rosetta/resources.jsonl) · [T0815 resource trace](/mnt/proteinlab-ssd/.local/evidence/casp-classical-v1/T0815-D1/rosetta/resources.jsonl)

## Theoretical cost

Let `L` be query length, `m` fragment length, `F_m` the number of eligible donor windows for that length, and `K` the retained fragments per query window. The expressions below give costs for individual operations under stated assumptions. Native wall time also depends on data access, implementation details and the work actually admitted at each stage.

| Engine | Time contributions | Space contributions | Search-space reduction |
| --- | --- | --- | --- |
| Rosetta Abinitio | A direct scan scoring `m` paired residues for every query and donor window costs `O(sum_m (L−m+1) F_m m)` before bounded selection. The native trajectory cost also includes attempted moves times their scoring cost, plus all-atom relaxation of selected decoys. | Fragment retention is `O(sum_m (L−m+1) K m)` if each fragment stores its coordinates. Add the resident library, pose/scoring workspace and file-backed decoys. | Select 3- and 9-residue fragments with sequence-derived secondary-structure guidance. Use staged centroid Monte Carlo before all-atom relaxation. |
| HH-suite plus RosettaCM | Pairwise dynamic programming over a query HMM of `L` columns and a template HMM of `H` columns has `O(LH)` cells per compared template. Account separately for profile scanning, threading the selected alignments, fragment picking, Hybridize and FastRelax. | An explicit dynamic-programming matrix takes `O(LH)` cells. HH-suite's implementation uses reduced score storage and compressed backtraces. Retaining `T` aligned template conformations takes `O(TL)` coordinate sites, in addition to scoring workspace and the template database. | Use homologous aligned segments to constrain the assembly search. Sample unaligned regions with fragments and recombine aligned template segments where supported. |
| QUARK QE | Add three iterative PSI-BLAST searches, network predictions, fragment selection, REMC and refinement. For `J` independent searches, `R` replicas, `C` cycles and `M` proposed moves per replica per cycle, the native search undertakes up to `JRCM` proposals under a fixed schedule. The cost of a proposal includes the native score evaluation. Adjacent-replica exchange adds `O(JRC)` attempts under a full neighbor pass per cycle. | Live coordinates require `O(RL)` sites per independent process, before native scoring buffers and fragment caches. Retaining `S` coordinate samples takes `O(SL)` coordinates. Running independent processes concurrently can multiply their private memory. | Select original sequence/profile-dependent 1–20-residue fragments and use temperature exchange to escape basins. SPICKER clusters retained traces before refining the selected representative. |

Pairwise RMSD clustering over `S` admitted samples takes `O(S²L)` work for a full pair table with fixed residue correspondence. Holding such a table takes `O(S²)` additional space. The installed QUARK program reports both retained and admitted sample counts. The total number of trajectories and the number of pairwise inputs to clustering are different measurements. [SPICKER](https://doi.org/10.1002/jcc.20011) · [QUARK](https://doi.org/10.1002/prot.24065)

The cost of scoring depends on the active term and neighbor search. An exhaustive atom-pair calculation takes quadratic work in atom count, while bounded local terms need linear work. The number of search attempts provides a workload count, and convergence requires separate evidence. [Rosetta fragment picking](https://doi.org/10.1371/journal.pone.0023294) · [HH-suite 3](https://doi.org/10.1186/s12859-019-3019-7) · [RosettaCM](https://doi.org/10.1016/j.str.2013.08.005)
