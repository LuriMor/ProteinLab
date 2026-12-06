# ProteinLab-CASP accuracy experiments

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

## Other verification

The managed API and CUDA worker completed an opt-in Hybrid v3 run for T1152-D1, fitted 46 ESMFold anchors in 78 evaluations and returned a valid backbone within the 512-evaluation total. The receipt records the PDB, mmCIF and JSON artifact hashes. The temporary test run was removed afterward.

An incremental Cα restraint cache agreed bit for bit over 2,304 single-candidate checks. Changed proposals ran at 0.45–0.84× the speed of full recalculation. The production CUDA scorer keeps the existing full batched restraint term. [Prototype report](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-incremental-restraint-v1/REPORT.md)

| Evidence root under `/mnt/proteinlab-ssd/.local/evidence/` | Receipt |
| --- | --- |
| `proteinlab-casp-hybrid-anchor-ablation-v1` | `accuracy.json`, SHA-256 `510897ea47ebf3c89ea1e3a427a58e7123abc389dccd9b44d4819f1f1987f916` |
| `proteinlab-casp-hybrid-anchor-ablation-v1` | `live-smoke.json`, SHA-256 `2ab4d716973a4687e5f34ee5ffcd224c8256de607c60227660074935e027d266` |
| `proteinlab-casp-masked-homolog-numPy-v1` | `accuracy.json`, SHA-256 `bd4e399538109770578b9f807b4dd7e40fce570edf5862624abf1bc88609a415` |
| `proteinlab-casp-profile-ablation-v1` | `accuracy.json`, SHA-256 `4d1ce32aae3b457ece77fa3242ae6457b58d40a2a9a2dba2657dfccb4ee05097` |
| `proteinlab-casp-profile-coupling-v1` | `precision.json`, SHA-256 `a4c812ef755c3e42f8e57b24f8d8eba9f23866bdc2c4da0622a0ab220812ed58` |
| `proteinlab-casp-prospective-v2` | `released-summary.json`, SHA-256 `c5f25728816c192ec69c20da1b3cedaba5a2bf064de50d989e8cb7537cdf230a` |
