# ProteinLab-CASP accuracy experiments

## Compacting local moves in Classical v4

An audit of the twelve fresh Classical v2 runs found zero selected Cα contacts within 8 Å between residues at least 24 positions apart. Those pairs accounted for 92.4–99.2% of the excess squared radius of gyration. Four selected models were byte-identical to the ideal helical initializer, including one for the β-rich T0872-D1. Only two of 288 retained models recovered any native contact in that separation class. Both search coverage and score preference therefore warrant testing. [Sealed diagnostic](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-overextension-audit-v1/REPORT.md)

Classical v4 draws 16 candidate internal φ or ψ angles from the existing residue-specific Ramachandran distribution conditioned on the other torsion. It nominates one candidate using the exact change in squared Cα radius. A single rotated suffix preserves both within-partition variances, so the change follows from two partition centroids and one bond rotation. The accepted population retains its existing N/Cα/C coordinates, with replacements on acceptance and swaps on replica exchange. Each nominated candidate still receives the full hard steric check and molecular evaluation. The saved summary counts the analytical trials independently of the scoring budget.

For a chain of length N and K candidate pivots, a prefix sum gives all partition centroids in O(N + K) work and O(N + K) temporary space per local move. The live coordinate cache uses O(BN) storage for B live temperature slots. The existing coarse score still takes O(N²) worst-case work. Lower radius is a proposal preference. It does not enter the final molecular objective. Other sources report the importance of generating chemically plausible tertiary configurations as well as local structure. [QUARK assembly and force field](https://pmc.ncbi.nlm.nih.gov/articles/PMC3370074/) · [Supersecondary motif assembly](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004419)

| Target | Selected GDT-TS, v2 → compact pivots | Best retained GDT-TS | Selected Cα Rg (Å) |
| --- | ---: | ---: | ---: |
| T1152-D1 development | 29.35 → 30.44 | 36.05 → 37.86 | 19.27 → 17.55 |
| T1006-D1 hold-out | 27.05 → 28.14 | 28.57 → 30.84 | 30.31 → 26.60 |
| T0815-D1 hold-out | 16.59 → 17.22 | 17.93 → 20.52 | 41.42 → 36.51 |
| Equal-target mean of hold-outs | **21.82 → 22.68** | **23.25 → 25.68** | 35.87 → 31.56 |

Each arm used three matched seeds, 512 CUDA scoring evaluations, eight slots, the same frozen experimental donor windows and no target assistance. On the development target, choosing the first conditioned draw instead of minimizing the analytic radius yielded 29.35 selected and 34.42 best retained GDT-TS. The exact radius calculation agreed with 500 Cartesian rebuilds within 5.97 × 10⁻¹³ Å². Compact pivots increased mean hard-invalid evaluations on the hold-outs from 57.5 to 81.2 per run. The measured gains are small and the independent accuracy remains below 40. The four-target v2 audit remains a separate baseline.

All nine integrated CUDA replays reproduced the selected and every retained PDB byte for byte. CPU smoke runs completed with valid backbones on the three targets. Migration 0016 enables v4 for Classical and retains existing catalogue identities. Its isolated rollback and re-upgrade preserved a saved v4 run. The managed v4 CUDA smoke used the same verified 60-row NR2013 profile on an ordinary sequence-only T1006 submission and completed 96 molecular evaluations and 592 analytical trials with a valid backbone.

## Modern evolutionary contacts on one development target

A single filtered UniRef search for public T1152-D1 through ColabFold/MMseqs2 returned a 456 KiB archive. Only its exact-query A3M was used. The service did not name the database snapshot. The reference was opened after ranking, and the entire experiment is labeled modern retrospective. At 70% observed columns, exact deduplication left 11,260 rows. With the current gap-aware weighting their effective depth was 10,401.38. At Cα distance below 8 Å and separation of at least 12 positions, mean-field direct coupling found 2/23 true contacts from the first 256 eligible rows and 12/23 from the full alignment. [Official ColabFold client](https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py)

| T1152-D1, three 512-call runs | Selected GDT-TS | Best retained GDT-TS | Selected Cα Rg (Å) |
| --- | ---: | ---: | ---: |
| No evolutionary restraints | 29.35 | 36.05 | 19.27 |
| First 256 rows, top 23 contacts | 30.80 | 37.50 | 14.92 |
| Full alignment, top 23 contacts | 34.78 | 36.96 | 12.18 |

The arms used identical fragment inputs and the stock v2 proposal mechanism. The contact arms used a one-sided Huber penalty beyond 8 Å at an exploratory 2 Å distance scale. Each selected full-alignment fold realized at most one ranked contact at the 8 Å threshold. The archive maxima and low realized contact counts support further testing of restraint realization and selection. Automatic production guidance remains limited to the established Hybrid policies. [Experimental basis for direct coupling](https://www.pnas.org/doi/10.1073/pnas.1111471108)

Computing sequence redundancy for the structural coupling audit now packs the five bits of each amino-acid index and its presence mask into 64-bit words. It counts exact pair identity and shared columns using population counts. For M alignment rows and N columns, pair work is O(M²⌈N/64⌉) word operations, with blocks of 32 query rows. The asymptotic cost in M is unchanged. Across 11,260 rows and 46 columns, median time over three runs went from 29.00 to 5.31 seconds and peak traced allocations from 40.85 to 18.41 MiB. Every weight matched bit for bit. These are reweighting measurements, prior to matrix inversion and folding.

## Optional anchor fitting in Hybrid v3

Hybrid v3 adds **Fit exact AI backbone anchors**, off by default. When enabled, the engine can initialize its own torsion backbone from a matched reference, then fit only the admitted Cα anchors. The existing confidence filter and, where available, mutually consistent PAE masks bound the anchor region. The fit consumes at most 128 evaluations and one quarter of the run budget, with a five-second local wall allowance. The original geometry, hard steric checks, fragment search, and packing remain in the pipeline. The engine records both the source and the actual number of anchor evaluations. The independent comparison remains available and identifies the source used to guide a run.

Affine-prefix geometry reconstructs every trial from target-sequence torsions. The fitter minimizes the proper-superposition residual on mapped anchors plus a soft penalty at the hard clearance boundary. For each torsion, the Cartesian derivative rotates the downstream atoms about its existing bond axis. The damped least-squares step projects out the rigid modes handled by the superposition. Every candidate supplied to the fold must pass the hard backbone filter. With a usable fit, the selected model minimizes source-anchor RMSD among physically admissible scored candidates and has its own molecular score. A failed fit falls back to the ordinary distance-guided search when those restraints are available. [Comparative modeling with spatial restraints](https://pubmed.ncbi.nlm.nih.gov/8254673/)

There are at most K = 2N−2 active torsions, A mapped anchors, and M pair residuals within the clearance margin. Each trial has O(N²) worst-case backbone pair screening. The Jacobian uses O((A+M)K) space, and the damped symmetric system uses O(K²) storage and O((A+M)K²+K³) work. The fit uses NumPy and has no additional runtime dependency. The existing GPU scorer still batches the subsequent molecular evaluations.

### Sealed guided measurements

| Test | Input distinction | Selected GDT-TS | Other checks |
| --- | --- | ---: | --- |
| T1152-D1 distance-guided Hybrid | Exact ESMFold prediction, 46 sparse distances, three matched 512-call runs | 34.06 mean | Same prediction and budget as the anchored arm |
| T1152-D1 anchored Hybrid | Exact ESMFold prediction, same distances plus 46 Cα anchors | 97.28 each | Best source-anchor RMSD 0.051 Å. The raw prediction also scored 97.28. |
| T1006-D1 projected backbone | Pre-CASP 3W5X homolog, 72 of 77 mapped residues | 58.44 | 3.877 Å homolog-anchor RMSD and 28 hard backbone intersections in the preliminary projection |
| T1006-D1 fitted backbone | Same source and mapping, 128 NumPy fit evaluations | 94.48 | 0.218 Å homolog-anchor RMSD, 1.555 Å experimental Cα RMSD, zero hard backbone intersections |

The T1006 fit used the separate dated four-profile benchmark library and its verified HHsearch mapping. The coordinates came from the homolog. Experimental assessment ran after export. This was a standalone template-assisted experiment using the same fitter. Published RosettaCM scores used separate modeling and refinement settings. [Native benchmark and template provenance](CASP_BENCHMARK.md) · [E: resource catalogue](PROTEINLAB_CASP_RESOURCES.md)

## Profile information and independent folding

The retained PSI-BLAST reports against NR2013 yielded effective first-round depths of 198.58, 54.33 and 97.67 for T1152, T1006 and T0815. The exact-query projector checks coordinates and sequence letters, filters by e-value and coverage, and deduplicates subject projections. It supports explicitly selected search iterations. The development ablation projected round one, capped the query plus aligned rows at 256, and used the existing weighted BLOSUM62 fragment ranking. A scientist can call `project_blast_text(report, sequence, iteration=1).a3m()`, save the A3M on E:, and pass its path to `prepare(alignment_path=...)`. The reports, raw alignment strings, and scientific outputs stay outside Git.

| Target | Query-only mean GDT-TS | First-round alignment mean GDT-TS |
| --- | ---: | ---: |
| T1152-D1 | 29.35 | 31.16 |
| T1006-D1 | 27.05 | 28.35 |
| T0815-D1 | 16.59 | 16.75 |
| Equal-target mean of the two reused hold-outs | 21.82 | 22.55 |

The means use three identical seeds and 512 evaluations per condition. A separate precision audit ranked mean-field direct-coupling scores at sequence separation ≥12 against Cα contacts below 8 Å. Its top half-length recovered 1/23, 9/38 and 7/53 true contacts. The sparse restraints therefore still come from declared structural guidance rather than these uncalibrated evolutionary rankings.

### Fresh preregistered retrospective cohort

Four additional ordinary soluble proteins or domains were selected and mapped before any fold. The independent scorer used the first deposited model and verified full correspondence over the stated assessment intervals. All 12 pinned Classical v2 runs at release `014546f` used 512 evaluations and had valid backbones.

| Target | Tested residues | Mean selected GDT-TS | Mean best retained GDT-TS |
| --- | ---: | ---: | ---: |
| T0816-D1 | 68 | 26.10 | 29.29 |
| T0872-D1 | 88 | 13.54 | 17.52 |
| T0892-D2 | 110 | 17.95 | 18.41 |
| T1155-D1 | 104 | 18.51 | 21.79 |
| Equal-target mean | | **19.03** | **21.75** |

The selected models remained overextended on all four targets. Independent Classical accuracy is below the 40 GDT-TS milestone. The masked-coordinate gains depend on declared structural observations and are evaluated separately.

### Pseudolikelihood couplings on matched alignments

A contact-only screen compared official PLMC pseudolikelihood couplings with the existing mean-field and mutual-information ranks. Each method used the same rows, high-coverage variable columns and exact identity weights. Before experimental scoring, the screen fixed the primary outcome as precision among the top L/5 ranked pairs at least 24 positions apart, counting Cα distances below 8 Å. [Official PLMC source and protein options](https://github.com/debbiemarkslab/plmc/blob/18c9e55e3bd2f14f4968be19a807b401996c929a/README.md) · [Sealed ranking and assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-plmc-contacts-v1/REPORT.md)

| Target | PLMC | Mean-field | Mutual information |
| --- | ---: | ---: | ---: |
| ACBP-2ABD | 9/17 | 11/17 | 10/17 |
| T0816-D1 | 1/13 | 0/13 | 1/13 |

On ACBP, PLMC recovered 27 of the top 43 contacts at separation at least 12 versus 21 for mean-field. It reached the frozen 100-iteration cap at 71.4 seconds with one effective OpenMP thread. T0816 converged in 2.3 seconds, with seven effective rows and limited inference depth. PLMC missed the prespecified long-range gate on both targets, and the screen stopped before folding. [Full assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-plmc-contacts-v1/assessment.json)

## Matched native fragment supply in Classical v4

A sequence-only comparison replaced the three 3-mer and three 9-mer proposals at each query position with rank-preserving candidates from the local 2011 VALL banks. It screened exact targets and high-overlap donors, and kept the original proposal counts, all other widths, secondary-state information, molecular score and search schedule. The picker logs identify Rosetta 2025.37 as the fragment producer. All 18 CUDA folds used eight trajectories and 512 scoring evaluations. [Bank provenance and validation](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-native-fragment-inputs-v1/REPORT.md)

| Fixed target mask | Empirical fragments | Position-matched fragments |
| --- | ---: | ---: |
| T1152-D1 | 29.89 | 30.44 |
| T1006-D1 | 28.57 | 28.25 |
| T0815-D1 | 16.91 | 16.75 |
| Equal-target hold-out mean | 22.74 | 22.50 |

All selected and retained models passed independent backbone geometry and hard-steric checks. The hold-out mean of each seed's best retained candidate rose from 23.87 to 24.16, while selected accuracy fell 0.24 points. The precomputed native fragment picker required 281–593 wall seconds per target. The study measures conditional folding from cached data, with differing input preparation costs. [Independent assessment and reproduction](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-native-fragment-folds-v1/independent-assessment/REPORT.md)

An independent source pilot estimated long-range distance profiles from fragments placed on the same screened nonhomologous VALL donor. It allowed one vote per donor PDB and query pair. With 25 fragments per position, all three targets had zero eligible inferred contacts. Expanding to 200 nominal fragments per position produced 80, 452 and 978 query pairs with any donor support, but only one met the fixed support requirement of four donor PDBs and two short-distance votes. Its experimental Cα distance was 31.60 Å, above the 8 Å contact cutoff. The pilot stopped before folding. Published QUARK profiles use their own fragment producer and selection, so this result is specific to the cached Rosetta selection and the frozen filters. [QUARK distance profiles](https://pmc.ncbi.nlm.nih.gov/articles/PMC3370074/) · [Sealed pilot and mask checks](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-v7-transfer-assessment-v1/FRAGMENT_CONTACTS.md)

## Hard-clash screening during compact pivot nomination

An E-only Classical prototype ranked the same 16 Ramachandran-supported pivots by compactness and tested each candidate for new cross-pivot nonlocal backbone overlaps. It rotated only the moving suffix and used a sparse sweep for the hard cutoff. The selected nominee still went through the unchanged full scorer. Three matched CPU seeds per target and arm used 512 full evaluations and the same secondary guidance.

| Target | Mean invalid evaluations, baseline → screened | Selected GDT-TS, baseline → screened |
| --- | ---: | ---: |
| T1152-D1 | 90.7 → 37.7 | 29.89 → 30.25 |
| T1006-D1 | 89.0 → 50.7 | 27.70 → 27.38 |
| T0815-D1 | 76.0 → 52.7 | 16.91 → 16.75 |

All 18 selected models passed independent backbone and hard-steric checks. They recovered zero native contacts within 8 Å at sequence separation at least 24. Wall times varied under host load. This screen reduced wasted full evaluations, with little effect on structural accuracy, so it remains a prototype. [Matched assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-clash-aware-pivots-v1/selected-assessment.json)

## Classical generation still limits selection

An independent audit of the released v4 CUDA archives placed the two original held-out targets at 22.68 selected GDT-TS and 25.68 when choosing the best retained model for each seed using experimental hindsight. Both selections recovered zero native Cα contacts at separation ≥24. Across all their retained candidates, T1006 realized 16 of its 64 experimental long contacts, with seven meeting a separate tangent-orientation check, and T0815 realized zero of 54. Valid evaluation-only controls from the previously sealed Hybrid archives scored 89.94 and 84.20 on the same masks and recovered 50 and 46 native long contacts. These controls use the same fixed-valence representation and establish that it can express substantially better folds. [Independent archive and geometry audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-v4-oracle-v1/REPORT.md)

The exact published Rosetta `env + cbeta` subtotal preferred the hard-clear high-GDT controls to every Classical archive model. Its within-archive reranking improved the two held-outs by only 0.14 points on average. The stock objective ranked the 89.94 T1006 control below every Classical candidate. The control's soft steric and torsion terms accounted for most of that difference. A separate fixed-budget fragment-tiling initialization changed T1152/T1006 selected GDT-TS from 30.44/28.14 to 32.25/28.57, with zero selected native long contacts in both arms. Five of seven contact-bearing tiled T1006 starts failed hard sterics. [Score decomposition](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-v4-oracle-v1/REPORT.md) · [Fragment-tiling CUDA experiment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-topology-starts-v1/REPORT.md)

## Profile-conditioned secondary structure and fragment ranking

PSIPRED 4.1 processed the cached NR2013 PSI-BLAST matrices in 0.27–0.32 seconds per case. Confidence-argmax agreement with three-state experimental DSSP rose from 69.57% to 95.65% on T1152, 57.14% to 93.51% on T1006, and 67.92% to 85.85% on T0815. The fixed-budget CUDA search used those improved confidences in the existing initializer with the same prepared fragments. Selected GDT-TS changed 29.89→32.43, 28.57→27.92 and 16.91→16.82. Every selected model recovered zero native long contacts and zero experimental strand labels. All 450 candidate exports passed independent physical checks. [Source-verified secondary audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-profile-secondary-v1/REPORT.md) · [18 matched CUDA folds](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-profile-secondary-fold-v1/REPORT.md)

Using the same profile secondary prediction in both arms, a separate CPU experiment ranked donors by the sum of query secondary confidences at their deposited DSSP states, then by ordinary BLOSUM62 sequence compatibility. It kept three fragments at each occupied width and position. Mean selected GDT-TS changed from 32.43 to 33.15 on T1152, 28.57 to 28.90 on T1006, and 16.82 to 16.75 on T0815. All 18 selected structures recovered zero native long contacts. [Published secondary similarity](https://docs.rosettacommons.org/manuals/latest/core%2Bprotocols/d6/d61/namespaceprotocols_1_1frag__picker_1_1scores.html) · [Matched CPU assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-secondary-fragment-rank-v1/assessment.json)

## Distance information from native QUARK decamers

The existing QUARK preparation retained 200 ranked ten-residue fragments per window. A new audit pooled Cα distances where two query sites had placements on the same screened donor chain. It limited each PDB to one vote per pair and required at least four supporting PDBs and two short-distance votes. Using only the frozen rankings and an 8 Å contact threshold, the top L/5 pairs at separation ≥24 recovered 4/9, 9/15 and 20/21 experimental contacts on T1152, T1006 and T0815. At separation ≥12, the top L/2 recovered 11/23, 31/38 and 52/53. The T0815 long-range list covered 17 residues and five coarse position blocks. Donor dates are incompletely verified, so these are retrospective tests. [Published QUARK distance profiles](https://pmc.ncbi.nlm.nih.gov/articles/PMC3370074/) · [Sealed precision and recall](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-fragment-distance-v1/assessment.json) · [Contact coverage](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-fragment-distance-v1/coverage-diagnostic.json)

| Matched CPU target | Classical v4 | QUARK contacts in score | Contact fitting and score | Selected native long contacts, v4 / score / fit |
| --- | ---: | ---: | ---: | --- |
| T1152-D1 | 29.89 | 37.68 | 36.23 | 0.00 / 0.67 / 0.33 |
| T1006-D1 | 27.70 | 23.05 | 26.08 | 0.00 / 2.67 / 0.00 |
| T0815-D1 | 16.91 | 18.32 | 19.18 | 0.00 / 0.33 / 0.00 |

The independent ProteinLab search used three seeds and exactly 512 evaluations per fold, with 120 fitting calls charged to each contact-fit run. All 27 selected models and retained archives passed the geometry checks. The score-only arm improved the best retained mean on both held-outs, from 29.12 to 32.58 on T1006 and from 18.95 to 20.91 on T0815. Neither intervention met the selected-accuracy gate across both held-outs. A concurrent CUDA preflight ended before producing a complete run. All measured comparisons above use matched CPU execution. [Fixed-mask contact ablation](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-fragment-folds-cpu-v1/assessment.json)

A separate deterministic embedding used the broad donor-distance medians and robust spreads, including longer distances and local virtual bonds. It used signed donor Cα volumes to choose the hand before checking the experimental coordinates. The three raw traces scored 51.63, 43.18 and 71.93. Some consecutive virtual bonds were as short as 2.03 Å. Direct constructive lifting and hard-clearance fits produced valid backbones at 51.09 on T1152 and 33.77 on T1006. Neither T0815 fit returned a hard-clear result. The raw scores measure the information present in the inferred shape. [Raw metric assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-metric-v1/assessment.json) · [Direct fixed-valence reconstruction](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-metric-lift-v1/assessment.json)

A bounded Cα regularization pass used the published PULCHRA virtual-bond, angle, exclusion and positional terms. The Python implementation used L-BFGS-B and treated each benchmark as an intact trans chain. The fixed-valence lift then used one candidate per initial roll. The former two-candidate rule placed both T0815 trials in the same roll, and the expanded rule found two hard-clear solutions. A final WCA repair within 1 Å of each fitted trace reduced the T1006 and T0815 soft-steric scores from 63,725 to 992 and from 54,932 to 2,262. [PULCHRA Cα terms](https://pmc.ncbi.nlm.nih.gov/articles/PMC2692024/) · [Distinct-roll fits](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-metric-regularized-v1/distinct-rolls/assessment.json) · [Verified repairs](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-metric-regularized-v1/clearance/assessment.json)

| Retrospective CUDA panel | Stock Classical v4 GDT-TS | Fragment-metric variant GDT-TS | Mean native long contacts, stock → fragment |
| --- | ---: | ---: | ---: |
| T1152-D1 | 29.89 | 50.00 | 0 → 10 |
| T1006-D1 | 28.57 | 42.53 | 0 → 15 |
| T0815-D1 | 16.91 | 70.75 | 0 → 35 |
| Equal-target mean | 25.12 | 54.43 | |

Each arm used three seeds per target and 512 charged evaluations. The fragment arm charged 424–426 evaluations to initialization and repair and used the remaining 86–88 for the existing anchor fit and molecular search. The selected GDT-TS on each target matched the deterministic repaired seed's score across all three seeds. The identical accounting and independent physical checks covered all 450 exports. The original experimental Cα maps entered only scoring. These three targets had already informed development, and the existing fragment bank has incomplete donor-age provenance. The method remains experimental pending transfer. [Matched CUDA assessment and work records](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-fragment-metric-fold-v1/assessment.json)

The tracked `bootstrap_fragment_metric` research entry point accepts donor placements and Cα coordinates from a prepared fragment bank. The optional `fragment-metric` package extra supplies the pinned SciPy solver. Replaying the three prepared banks reproduced all three repaired PDBs byte for byte at 426, 426 and 424 charged evaluations. Bootstrap alone took 2.32, 4.36 and 6.76 seconds with single-threaded CPU math on the local worker. Those timings exclude donor retrieval, fragment parsing and the ensuing CUDA search. [Tracked bootstrap](/home/tai/code/proteinLab/src/proteinlab/research/fragment_bootstrap.py) · [Reproduction receipt](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/bootstrap-replay.json)

An independent sequence screen flagged 23, 10 and 10 additional donor PDBs on the three original masks. It used local BLOSUM62 alignments, greater than 30% identity and at least 65% coverage of the shorter sequence. Some passes covered small parts of longer donor chains. The sensitivity test removed all chains of each flagged PDB and retained the original ranks and the 512-evaluation budget. The original fragment arm averaged 54.43 and stock averaged 25.12. All nine selected structures in this replay passed independent covalent and hard-steric checks. [Sequence audit with alignment spans](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/independent-assessment/original-decamer-provenance-spans.json) · [Matched exclusion sensitivity](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-homology-sensitivity-v1/assessment.json) · [Independent geometry audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-homology-sensitivity-v1/independent-selected-physics.json)

| Target | Filtered fragment GDT-TS | Local Rosetta Abinitio | Local QUARK QE | Historical classical model re-score |
| --- | ---: | ---: | ---: | --- |
| T1152-D1 | 53.26 | 33.70 | 62.50 | Unavailable |
| T1006-D1 | 42.53 | 30.84 | Timed out | 99.03, template-based YASARA |
| T0815-D1 | 16.91 | 21.93 | Timed out | 88.68, template-based RosettaCM |
| Equal-target mean | 37.57 | 28.82 | | |

Every value in a row uses the same residue mask. The native engine runs use their published workflow inputs and their own sampling budgets. [Native runs](/home/tai/code/proteinLab/docs/CASP_BENCHMARK.md) · [Archived submissions](/home/tai/code/proteinLab/docs/PROTEINLAB_CASP_BENCHMARK.md)

For T0815 the filtered raw trace still reached 71.70 GDT-TS versus 71.93 before filtering. Both regularized traces stayed above 71. The filtered fixed-valence lift failed to return a hard-clear seed, spending 362 calls and leaving 150 for ordinary search. A follow-up trans-peptide bridge used 435 charged calls including the original failure and still found no clear projection. Prioritizing fewer hard clashes during the analytic beam's prefix selection also produced no clear projection under the original 362-call schedule. The loss occurred during backbone reconstruction. [Raw and regularized trace attribution](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-homology-sensitivity-v1/shape-attribution-assessment.json) · [Trans-peptide bridge attempt](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-homology-sensitivity-v1/bridge/seal.json) · [Prefix clash attempt](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-homology-sensitivity-v1/prefix-clash/seal.json)

The E-backed native donor reader verified all 40,400 original decamers and preserves exact window and donor offsets. The legacy text bank's ψ value belongs to the preceding residue. The binary source and coordinate-derived calculation give physical φ and ψ for the current residue. The source is memory-mapped in place, with a 2.06 MB index and no coordinate copy. This gives reproducible donor access for new ranking experiments. [Reader and parity report](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-direct-reader-v1/REPORT.md)

An independent VALL prototype reused the July 2011 local archive. Its profile and secondary-state L1 ranker retained 1,024 distinct PDBs per decamer start in 5.53–11.64 seconds of single-core ranking after query profiles were available. One 23.47-second stream gathered and checked Cα coordinates for all four queries. Raw GDT-TS was 35.33 and 36.36 on T1152 and T1006, and 25.87 and 20.44 on ACBP and FABP1. This missed the predeclared 40-point raw-trace gate on both transfer targets, so the VALL route stopped before folding. [Rank and input coverage](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-vall-decamer-retrieval-v2/REPORT.md) · [Geometry gather](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-vall-ca-gather-v1/REPORT.md) · [Raw-shape assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-vall-shape-v1/assessment.json)

### Frozen method transfer

| Experimental model and mask | Stock GDT-TS | Fragment variant GDT-TS | Raw inferred Cα GDT-TS | Native preparation wall |
| --- | ---: | ---: | ---: | ---: |
| ACBP 2ABD model 1, A1–86 | 22.87 | 22.97 | 22.67 | 523.37 s |
| FABP1 2L67 model 1, A2–127 | 10.25 | 10.25 | 33.13 | 502.10 s |
| Equal-target mean | 16.56 | 16.61 | 27.90 | |

Both arms used the same predicted local secondary structure, stock fragment library, eight trajectories, three seeds, and 512 charged evaluations on the CUDA-backed search path. ACBP charged 426 bootstrap calls and lowered mean Cα RMSD from 34.67 Å to 13.39 Å, while gaining 0.10 GDT-TS. FABP1 charged 362 calls in an unsuccessful projection and spent the remaining 150 on its predeclared unanchored fallback. Independent verification checked the twelve selected and 288 retained entries before scoring, and the assessment replay matched both receipts byte for byte. The variant failed the prespecified gate of mean GDT-TS ≥40 and a gain ≥10 on each target. [Frozen protocol](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/independent-assessment/ASSESSMENT_PLAN.json) · [Independent final scores](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/independent-assessment/assessed/assessment.json) · [Raw shape scores](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/raw-diagnostic/assessment.json)

The two experimental structures were kept out of prediction. The native pack contains related proteins, including a deposited FABP1 chain with exact sequence identity that appeared in the development banks and was excluded from the FABP1 transfer bank. The transferred fragment inputs use conventional learned local solvent and torsion features. Donor release dates and training membership remain incompletely documented. Exact-mask sequence-only Rosetta, QUARK and historical coordinate baselines were unavailable for these two transfer cases. The results support retaining Classical v4 while testing stronger target-specific tertiary signals. [Donor and baseline provenance](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/independent-assessment/PROVENANCE.md) · [Transfer donor audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-decamer-transfer-v1/independent-assessment/transfer-decamer-provenance.json)

### Template-supported FABP1 control

The VALL screen found an independently deposited apo rat intestinal FABP donor, 1IFC chain A, at 27.42% identity across 124 of the 126 FABP1 query sites. This falls below the frozen 30% sequence-identity exclusion. The family match contributes comparative-modeling evidence. In the same bank, 92 query positions supported one coherent decamer register. ACBP had zero coherent donor groups spanning at least 65% of the query. [Donor ranking and exclusion audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-chain-audit-v1/REPORT.md) · [Deposited apo 1IFC](https://www.rcsb.org/structure/1IFC)

| FABP1 A2–127, three seeds | Anchored sites | Mean selected GDT-TS |
| --- | ---: | ---: |
| Stock Classical | 0 | 10.25 |
| Coherent decamer register | 92 | 10.19 |
| Gapped sequence alignment | 124 | 67.66 |

The two template arms used Cα coordinates from the checked VALL donor and copied original donor torsions only across consecutive mapped pairs. The pilot used deposited alternate conformer A uniformly and froze that choice before predicting. The 92-site mask failed hard-clear fitting in all three runs. The gapped mask returned a hard-clear fit 1.57 Å RMSD from its donor anchors and selected the same 67.66 GDT-TS model in all three seeds. Each run charged 128 fitting and 384 ordinary calls. The three gapped-mask runs took 4.33–4.37 seconds apiece after input preparation. All 150 new exports passed independent covalent and steric checks. This is one retrospective template-supported case. The two anchor masks differ in register as well as coverage. [Frozen masks](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-chain-audit-v1/masks-sealed.json) · [Matched CUDA assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-fabp1-threading-altloc-a-v1/assessment.json)

A separate eIF1 donor screen set a 90%-paired-coverage gate before ranking. It examined 16,800 VALL spans, excluding 27 PDBs under the same exact-accession, exact-substring and close-sequence rules. Zero admitted chains passed the coverage gate. The experiment stopped at donor screening. [Sealed eIF1 screen](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-eif1-classical-chain-screen-v1/REPORT.md)

On one FABP1 follow-up seed, eight ordinary fragment and random starts supplied conformations at the unmapped sites of the 92-site mask. Twelve of the original fourteen hard overlaps occurred entirely within mapped sites. Varying the unmapped torsions returned no hard-clear fit in the remaining budget and scored 10.12 GDT-TS after fallback. [Masked-tail diagnostic](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-fabp1-threading-altloc-a-v1/masked-tails/seal.json)

### T0815 reconstruction control

Author-source PULCHRA 3.06 and its independently packaged build reproduced all 12 fixed-Cα control exports byte for byte. The raw and regularized traces of T0815, ACBP and FABP1 retained the input Cα coordinates to 0.00052 Å RMSD or better. All twelve failed the fixed-valence checks and had hard overlaps. The regularized T0815 reconstruction retained one hard overlap and a maximum bond-length deviation of 0.392 Å. A single refit from its reconstructed torsions reduced T0815's hard overlaps from 23 to 4 in 60 additional calls. It produced no eligible model under the 512-call cap. [Independent PULCHRA control](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-pulchra-backbone-controls-v1/REPORT.md) · [Sealed torsion refit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-t0815-pulchra-torsion-refit-v1/seal.json)

### Ubiquitin and native villin controls

| Exact experimental mask | Classical query only | Classical alignment profile | Hybrid v8 | Local Rosetta Abinitio | Local QUARK QE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human ubiquitin 1UBQ A1–76 | 20.73 | 20.94 | 85.86 | 34.54 | — |
| Chicken villin 1VII A42–76 | 43.33 | 41.43 | 73.57 | 45.71 | 72.86 |
| Equal-target mean GDT-TS | 32.03 | 31.19 | 79.72 | 40.13 | — |

The prediction inputs were the exact native sequences. The villin mask excludes the recombinant leading methionine. The retained archived 36-residue Rosetta and QUARK runs used that methionine and are outside this comparison. The reference masks were frozen before prediction. Both native folds are historically familiar and their learned-model training membership is unknown. [Ubiquitin deposition](https://www.rcsb.org/structure/1UBQ) · [Villin deposition](https://www.rcsb.org/structure/1VII) · [Frozen masks and input receipts](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v1/ready-packets.json) · [Construct audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v1/local-rosetta/archival-construct-audit.json)

ProteinLab used three seeds per arm, eight trajectories and 512 charged CUDA-backed evaluations. The profile-only and Hybrid arms shared the conditioned UniRef alignment, stock library and local secondary structure. The Classical profile used at most 256 rows. Rosetta 3.15 used one seed, three decoys, cycle multiplier 1 and its own fragment picker, relaxation and native selection. Its full local wall time was 304.71 seconds for ubiquitin and 141.23 seconds for villin. Hybrid folding averaged 1.60 and 0.83 seconds from prepared inputs. Packet inference added 8.88 and 7.71 seconds, separately from remote alignment retrieval. The timings describe distinct workloads. [ProteinLab matched assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-prospective-passive-methods-v1-conditioned/assessment.json) · [Ubiquitin Rosetta audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v1/local-rosetta/UBQ-1UBQ/audit.json) · [Villin Rosetta audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v1/local-rosetta/VILLIN-1VII-native/audit.json)

QUARK completed the exact 35-residue villin run within its 1,800-second cap. One native run used 500 replica-exchange cycles and 40 replicas, followed by clustering and refinement. It spent 404.28 seconds in preparation and 1,104.69 seconds in replica exchange. Total local wall time was 1,721.88 seconds. The sealed selected PDB scored 72.86 across all 35 experimental Cα sites, 0.71 below Hybrid on this target. It had zero hard intersections across all 39,645 observed eligible heavy-atom pairs and omitted the terminal OXT. Guidance and workloads differed across methods on the shared experimental mask. [Independent Villin comparison](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v1/local-quark/terminal-comparison.json)

The exact villin native preparation also supplied 5,200 decamers for an independent regularized fragment-metric test. Whole-PDB exclusion removed native, exact and close-sequence donors under the existing identity and coverage rules. The filtered bank retained 4,758 decamers, supported 594 of 595 pair distances and covered all 35 query sites. Its sealed raw Cα trace scored 52.14 GDT-TS, passing the fixed 40-point raw gate. The tracked fixed-valence bootstrap reproduced the raw arrays byte for byte and yielded a hard-clear seed. Each guided CUDA run charged 426 calls to bootstrap, 21 to anchor fit and 65 to coarse search. [Filtered raw trace](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-native-fragment-metric-screen-v1/REPORT.md) · [Bootstrap record](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-native-fragment-fold-v1/bootstrap.json)

The fragment-guided Classical variant selected 52.14 GDT-TS in all three seeds. Matched stock replays reproduced the original 43.33 mean and all three selected PDB hashes. The new variant gained 8.81 points and remained 20.72 points below native QUARK. All 150 exports passed independent fixed-valence and hard-steric checks. The final model's reduced WCA subtotal was 1,801 and atomic refinement was disabled. Bootstrap took 1.70 seconds after matched-input preparation, and the subsequent CUDA fold took 0.24–0.25 seconds. The reuse timings exclude the original 359.05-second native fragment picker. This is one positive native-mask transfer of the cached-fragment method. [Controlled CUDA assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-native-fragment-fold-v1/assessment.json) · [Independent physical verification](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-native-fragment-fold-v1/verified-before-native.json) · [Preparation costs](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-native-fragment-fold-v1/preparation-accounting.json)

### Villin archive and donor evidence

On the sealed fragment-guided archive, minimum molecular energy averaged 42.86 GDT-TS, minimum weighted donor-distance residual selected 52.14, and the experimental best-per-seed mean was 53.57. The fragment-guided selection recovered none of the three native Cα contacts below 8 Å at sequence separation ≥24 and made 18 false contacts under that definition. None of its 67 unique retained backbones recovered one. The error was present before reconstruction. For example, the same-donor median placed Asp44 and Leu69 at 5.25 Å across 96 PDBs, against 16.56 Å experimentally. [Archive rankings](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-archive-attribution-v1/assessment.json) · [Segment and contact attribution](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-segment-attribution-v1/assessment.json)

Three sealed raw-trace ablations kept the same fragment exclusions. Requiring equal donor and query spans removed all 65 supported pairs at separation ≥24 and scored 50.71 versus 52.14 stock. Using smooth Gaussian donor mixtures to retain alternative distances scored 52.14 at the same 48 updates. Substituting canonical local α distances only in sequence-predicted helical runs scored 53.57. Each missed its fixed five-point gain gate. A separate native-free donor screen found 25–130 qualifying PDBs per fixed four-residue helix pair on villin and 13–31 on ACBP. Full helical coverage left zero three-helix bundles on either target. [Published distance profiles](https://zhanggroup.org/papers/2012_7.pdf#page=9) · [Donor spans](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-donor-span-v1/assessment.json) · [Mixture objective](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-distance-mixture-v1/assessment.json) · [Helix geometry](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-local-helix-metric-v1/assessment.json) · [Coherent donor counts](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-coherent-donor-register-v1/assessment.json)

A matched bootstrap experiment chose the lowest stock energy among hard-clear initial fits within 1 Å of the regularized source. It used the existing score calls and the same 512 total CUDA-backed evaluations as the closest-source rule. The selected starting roll changed from 3 to 1. Final selected WCA fell from 1,800.78 to 156.13 and all 75 treatment exports passed independent geometry checks. Mean selected GDT-TS fell from 52.14 to 50.71, outside the fixed one-point noninferiority margin. [Matched branch selection and scores](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-energy-guarded-bootstrap-v1/assessment.json)

### Independent fragment-metric transfer to ubiquitin

A bounded decamer preparation for exact human ubiquitin 1UBQ A1–76 took 251.08 seconds, including 186.06 seconds of fragment picking. After native and close-sequence whole-PDB exclusions, the metric retained 12,742 of 13,400 windows from 3,995 donor PDBs and supported 2,832 of 2,850 query pairs, including 1,366 at sequence separation ≥24. The raw Cα trace was sealed before experimental scoring and reached 61.84 GDT-TS on the frozen 76-site mask. [Decamer preparation](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-ubq-native-decamer-screen-v1/UBQ-1UBQ/result.json) · [Raw shape and exclusions](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-ubq-native-decamer-screen-v1/raw-screen/assessment.json)

The unchanged fixed-valence bootstrap replay reproduced all five archived input arrays. It spent 362 calls, including four 60-call fits, and returned no hard-clear seed. The preregistered transfer stopped before CUDA search. Instrumentation independently reproduced all four stops on the exact archived Cα input. Among 240 fitted states, the state nearest the regularized source was still 2.393 Å away with 19 hard overlaps. The state with fewest overlaps had eight at 4.289 Å from the source, including a 0.780 Å penetration between residue 4 Cα and residue 40 C. The four final incumbents had no hard-overlap pair in common. Both the count and depth exceeded the proposed local clearance gate, so the continuation optimizer was left unrun. The 61.84 result measures information in the raw trace. Ubiquitin still lacks a validated fragment-guided fold. [Fixed-valence stage stop](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-ubq-native-fragment-fold-v1/stage-stop.json) · [Instrumented fits](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-ubq-fragment-fit-instrument-v1/assessment.json) · [Local clearance eligibility](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-ubq-affine-clearance-v1/eligibility.json)

All 24 ProteinLab folds passed independent backbone verification. The additional selective-refinement arm retained the same GDT-TS on both targets and emitted no refined heavy-atom structures. Ubiquitin exceeded the current 64-residue atomic scoring limit. Villin used 35 charged atomic evaluations per seed and failed the hard-overlap gate in all three attempts. A full-precision Villin replay matched all 25 archived PDBs for the first seed. It isolated one remaining contact, between a fixed Asp3 Cβ and a movable Arg14 Nε, 0.050 Å inside the hard cutoff. [Work accounting and physical verification](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-prospective-passive-methods-v1-conditioned/verified-before-native.json) · [Atomic overlap attribution](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-atomic-audit-v1/audit.json)

In a separate first-seed research control, 34 ordinary atomic calls and one targeted full-model trial cleared this contact with an existing-library Arg χ3 deviation. The Asp44 Cβ–Arg55 Nε separation increased from 1.420 to 1.655 Å in author numbering, above the 1.470 Å cutoff. Backbone coordinates were bitwise identical. Both exported structures passed independent checks on all 287 heavy atoms and 39,926 eligible pairs. The nomination audit evaluated 61 local one-residue placements outside the 35 full-model calls. Replaying only the two priority χ3 deviations reproduced the accepted coordinates byte for byte. [Acceptance and accounting](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-selective-repacking-v1/before-native.json) · [PDB](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-selective-repacking-v1/villin-packed.pdb) · [mmCIF](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-selective-repacking-v1/villin-packed.cif) · [Independent export audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-villin-selective-repacking-v1/export-verification.json)

The direct Python option `fold(..., config=CaspConfig(refine=True), targeted_atomic_cleanup=True)` integrates that bounded trial. It checks the incumbent only when the final ordinary score is about to run. A single fixed–movable hard overlap can nominate a move if the movable atom uniquely ends a declared side-chain χ angle outside proline. The move comes from two deviations in the current rotamer group. Nomination requires 0.08 Å clearance beyond the existing hard cutoff and prefers the smaller displacement. The full score accepts the trial only if it lowers the existing packing objective and clears all eligible pair distances. A rejected trial consumes the scheduled score. The option defaults off. It adds one O(H²) scan for H heavy atoms and up to two local placements per run, reusing cached distances where available. [Covalent radii source](https://doi.org/10.1039/B801115J)

All six matched CUDA replays preserved the 150 selected and retained backbone PDB hashes. Villin exported hard-clear PDB and mmCIF models in all three seeds, compared with zero of three stock attempts. Each run used two local placements and one substituted score within the same 35 atomic and 512 total calls. Independent reparsing verified all 287 atoms and 39,926 pairs in each format. The minimum hard-clearance margin was 0.185 Å in both formats. The backbone and its 73.57 GDT-TS were identical to stock. Ubiquitin reached the existing 64-residue packing limit with zero atomic calls in all three runs. This is a targeted geometry result for the original development case. [Six-run verification](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-selective-atomic-fold-v1/assessment.json)

### SUMO1 and acylphosphatase controls

| Frozen experimental mask | Classical query only | Classical profile and PSIPRED | Hybrid v8 | Hybrid with Cartesian repair | Local Rosetta Abinitio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human SUMO1 1A5R model 1 A20–97 | 20.51 | 22.01 | 64.10 | 64.10 | 29.81 |
| Horse acylphosphatase 1APS model 1 A1–98 | 17.26 | 17.18 | 68.20 | 68.20 | 26.02 |
| Equal-target mean GDT-TS | 18.89 | 19.60 | 66.15 | 66.15 | 27.92 |

Each ProteinLab arm used three established seeds, eight trajectories and exactly 512 CUDA-backed scores. Both Classical arms used the same fragment bank. The conditioned Classical arm and both Hybrid arms used sequence-only PSIPRED and the existing 256-row profile cap on the two exact-query UniRef alignments. The Hybrid arms also used geometry packets inferred from up to 3,072 eligible rows. The input sequences and model-1 masks were frozen before inference. These are retrospective native structure controls with unknown pretrained-model training membership. Independent checks passed all 600 exported backbone entries across the Classical and Hybrid comparisons before native scoring. [SUMO1 deposition](https://www.rcsb.org/structure/1A5R) · [Acylphosphatase deposition](https://www.rcsb.org/structure/1APS) · [Frozen packet receipts](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v2/ready-packets.json) · [Classical assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-profile-transfer-v2/assessment.json) · [Hybrid assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-cartesian-clearance-transfer-v2/assessment.json)

Local Rosetta 3.15 used one seed, three decoys and its own fragment picking, folding and relaxation on each exact sequence. It completed in 318.70 seconds on SUMO1 and 397.74 seconds on acylphosphatase. Native-score selection returned the best-GDT decoy of the three on each mask. The NMR sensitivity check kept the same residues and reused the sealed predictions across all ten SUMO1 models and five acylphosphatase models. Hybrid stayed above Rosetta and Rosetta stayed above both Classical arms for every deposited model. Hybrid's across-model means were 64.07 and 63.49. The primary scores use the frozen model-1 endpoint. [SUMO1 Rosetta audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v2/local-rosetta/SUMO1-1A5R-native/audit.json) · [Acylphosphatase Rosetta audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-passive-transfer-controls-v2/local-rosetta/ACY-1APS-native/audit.json) · [NMR model sensitivity](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-native-model-sensitivity-v1/assessment.json)

Experimental re-scoring of the retained Classical archives put the mean best-per-seed GDT-TS at 25.53 and 23.29 for the SUMO1 query-only and conditioned arms, and at 18.11 and 18.88 for the acylphosphatase arms. The profile-plus-secondary arm gained 0.71 points overall and the archives stayed below the 40-point milestone. This bounds the benefit of reranking these particular Classical archives. [Classical archive scores](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-classical-profile-transfer-v2/assessment.json)

A fixed-depth covariation screen shared 3,072 high-coverage alignment rows per target across official PLMC, mean-field and mutual information. Among the top L/5 pairs at sequence separation ≥24 and with experimental Cα contact defined by a distance below 8 Å, PLMC recovered 7/15 and 10/19 on SUMO1 and acylphosphatase. Mean-field recovered 4/15 and 11/19 and mutual information recovered 3/15 and 8/19. The prespecified gate required at least 40% precision and a 15-point gain over each baseline on both targets. PLMC passed on SUMO1 and missed the comparative gate on acylphosphatase. Both fits reached the 50-iteration cap in 14.00 and 16.20 seconds on four CPU threads. The screen ended before folding. [Frozen rankings and assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-plmc-contacts-v2/assessment.json)

The unchanged VALL whole-chain screen found one possible remote template for SUMO1 and zero for acylphosphatase. The SUMO1 donor, 2FAZ chain A, shared an independently annotated ubiquitin-related family. Its gapped alignment covered 72/78 query residues at 19.44% identity. The matched template-supported run used the verified experimental donor geometry and 128 of the 512 calls for anchor fitting per seed. No fit cleared the hard gate. The three fallback folds averaged 21.15 GDT-TS versus 22.01 for profile Classical. All 75 new exported backbones passed independent checks before native assessment. Across the donor deletion, the map placed adjacent query Cα anchors 10.00 Å apart. Dropping either boundary anchor still left more than 10.60 Å across two query peptide steps. The fixed alignment pilot ended there. [2FAZ deposition](https://www.rcsb.org/structure/2FAZ) · [Chain screen](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-native-controls-vall-chain-screen-v1/REPORT.md) · [Template-supported scores](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-sumo1-remote-template-v1/assessment.json) · [Gap geometry](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-sumo1-remote-template-v1/gap-audit.json)

### Fragment metric costs

For D donor chains with up to N query placements each, the pair-observation pass has O(D·N²) worst-case work. It processes chains from one PDB at a time and keeps S pooled distance votes for exact medians, with O(N² + S) memory. Shortest-path metric completion and eigendecomposition cost O(N³), followed by R stress iterations at O(R·N²) time and O(N²) memory. The benchmark reuses cached QUARK preprocessing, whose original jobs took 26–117 minutes before replica exchange. Those times include profile generation and fragment selection. A sequence-only end-to-end speed advantage remains unmeasured. [Estimator](/home/tai/code/proteinLab/src/proteinlab/research/fragment_metric.py) · [Exact array replay](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-quark-metric-v1/tracked-parity.json) · [Native preparation timing](/home/tai/code/proteinLab/docs/CASP_BENCHMARK.md)

## Other verification

The managed API and CUDA worker completed an opt-in Hybrid v3 run for T1152-D1, fitted 46 ESMFold anchors in 78 evaluations and returned a valid backbone within the 512-evaluation total. The receipt records the PDB, mmCIF and JSON artifact hashes. The temporary test run was removed afterward.

An incremental Cα restraint cache agreed bit for bit over 2,304 single-candidate checks. Changed proposals ran at 0.45–0.84× the speed of full recalculation. The production CUDA scorer keeps the existing full batched restraint term. [Prototype report](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-incremental-restraint-v1/REPORT.md)

| Evidence root under `/mnt/proteinlab-ssd/.local/evidence/` | Receipt |
| --- | --- |
| `proteinlab-casp-overextension-audit-v1` | `summary.json`, SHA-256 `7cf494d79450c917df970a290e502b210b847d192e4c62199116132ce25d7a66` |
| `proteinlab-casp-conditioned-compaction-v1` | `accuracy.json`, SHA-256 `28ca4ec26035b5208599926dde3adb3339f6331de544ed56d06c3707fa0d78dd` |
| `proteinlab-casp-conditioned-compaction-transfer-v1/T1006-D1` | `accuracy.json`, SHA-256 `4847867e8c86d182af9c4e7c3b2357ffb5bd9275398fe351ef9b489d365da570` |
| `proteinlab-casp-conditioned-compaction-transfer-v1/T0815-D1` | `accuracy.json`, SHA-256 `908b6c77a1f137d06631d3062f2e9ec067ff360ab8166925b06a05425ad99b8b` |
| `proteinlab-casp-compact-release-v1` | `replay.json`, SHA-256 `5fdbb0b73b7d4aa5893903fd0517cb4481bd7734d0dd1998adb89ae3c6fe808f` |
| `proteinlab-casp-compact-release-v1` | `migration-check.json`, SHA-256 `758982938b7cea66bd9fcff50d0ff682d552079366ba8ec45b0b25c6a3a2515a` |
| `proteinlab-casp-compact-release-v1` | `live-classical-v4.json`, SHA-256 `d64b425f2ec76a89c25c17f8e9fead327a542b1a6a3bab3861b524f4196d6f5b` |
| `proteinlab-casp-uniref-t1152-v1` | `precision.json`, SHA-256 `9094ad55598b6fa165ced5393e54dac327cc0c283ff31612beb51422e67e26ac` |
| `proteinlab-casp-uniref-restraint-fold-v1-receipts` | `accuracy.json`, SHA-256 `7226f32e00f022f2d4b0346dda445770e81f82eed49f80eb271b5eca9c605d27` |
| `proteinlab-casp-packed-weights-v1` | `benchmark.json`, SHA-256 `e70d1ce9e03c93d7e01e2e1f58ad867c258f230f86bd43332c3cb378442ee20e` |
| `proteinlab-casp-hybrid-anchor-ablation-v1` | `accuracy.json`, SHA-256 `510897ea47ebf3c89ea1e3a427a58e7123abc389dccd9b44d4819f1f1987f916` |
| `proteinlab-casp-hybrid-anchor-ablation-v1` | `live-smoke.json`, SHA-256 `2ab4d716973a4687e5f34ee5ffcd224c8256de607c60227660074935e027d266` |
| `proteinlab-casp-masked-homolog-numPy-v1` | `accuracy.json`, SHA-256 `bd4e399538109770578b9f807b4dd7e40fce570edf5862624abf1bc88609a415` |
| `proteinlab-casp-profile-ablation-v1` | `accuracy.json`, SHA-256 `4d1ce32aae3b457ece77fa3242ae6457b58d40a2a9a2dba2657dfccb4ee05097` |
| `proteinlab-casp-profile-coupling-v1` | `precision.json`, SHA-256 `a4c812ef755c3e42f8e57b24f8d8eba9f23866bdc2c4da0622a0ab220812ed58` |
| `proteinlab-casp-prospective-v2` | `released-summary.json`, SHA-256 `c5f25728816c192ec69c20da1b3cedaba5a2bf064de50d989e8cb7537cdf230a` |
