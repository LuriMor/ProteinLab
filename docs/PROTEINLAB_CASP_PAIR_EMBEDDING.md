# ProteinLab-CASP Hybrid v6 pair-geometry initialization

Select **ProteinLab-CASP Hybrid** and enable **Learned pair geometry** in Advanced. With a verified exact-sequence packet on E: and at least 490 evaluations, v6 can start fragment search from a backbone built from the learned distributions. The Optimizer reports the initialization time and evaluations. The original search handles absent packets or unusable frames. The exact-coordinate guidance option takes precedence when enabled. The reference workflow retrieves ESMFold and AlphaFold DB models for independent comparison.

## Algorithm and evaluation budget

1. Build symmetric Cβ distance means from confident categorical distributions. Weight them by finite-range probability mass and inverse variance. Neighbor links keep the distance graph connected where predictions lack support. Shortest-path completion and classical scaling provide a three-dimensional seed for 48 weighted stress-majorization updates.
2. Test both mirror images. Estimate Cα–Cβ directions from the directed polar distributions and use the signed azimuth distributions to orient each local residue frame. Extract backbone torsions and rebuild each hand using ProteinLab's fixed-valence geometry. Rank the projected hands by the existing learned likelihood. When the packet cannot define a frame, return to the existing score-only search.
3. Fit Cα positions inferred in step 2 using the existing bounded torsion fitter. Apply a short L-BFGS cleanup in the same torsion coordinates using learned distances and angles, Ramachandran priors and a steric barrier. Reverse cumulative force and torque sums map the Cartesian derivatives to torsion derivatives. Only hard-clear backbones enter the fragment population. The existing scorer and consensus selection choose the saved model.

Initialization uses up to 245 of the same run evaluations and up to 35 seconds of the wall budget. This includes 49 stress measurements, up to two hand scores, up to 94 projection evaluations and up to 100 cleanup evaluations. The remaining calls go to the regular molecular search and optional heavy-atom refinement. The embedding and cleanup run on the CPU. The batched molecular scorer supports CUDA. The initializer consumes distribution-only inputs. Experimental structures enter independent assessment after prediction files are sealed. [trRosetta distributions](https://pmc.ncbi.nlm.nih.gov/articles/PMC6983395/) · [Weighted stress majorization](https://www.jstatsoft.org/article/view/v031i03) · [Protein distance geometry](https://pubmed.ncbi.nlm.nih.gov/2582141/)

## Original three-domain retrospective panel

All rows use the same exact Cα mask and experimental reference for each target. Hybrid v5 and v6 used the same pair packets, fragment inputs, secondary-state files, eight trajectories and three seeds at 512 evaluations. The local Rosetta and QUARK workflows used their own native inputs and production budgets. The independent assessment verified the PDB hash, exact sequence, covalent and chiral geometry, and nonlocal sterics on all nine selected and 216 retained v6 models.

| Target | Classical v4 | Hybrid v5 | Hybrid v6 selected | Hybrid v6 best retained | Rosetta Abinitio | Local QUARK QE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1152-D1 | 29.89 | 40.94 | **58.88** | 83.15 | 33.70 | 62.50 |
| T1006-D1 | 28.57 | 26.84 | **84.09** | 89.94 | 30.84 | Pending |
| T0815-D1 | 16.91 | 18.16 | **56.05** | 84.20 | 21.93 | Pending |
| Mean | 25.12 | 28.65 | **66.34** | 85.76 | 28.82 | |

Results are mean GDT-TS across the three seeds for each ProteinLab configuration, or the one native run for Rosetta and QUARK. Historical template-based predictions on these masks reached 99.03 for T1006-D1 (YASARA) and 88.68 for T0815-D1 (Robetta RosettaCM). The full staged CUDA replay used 245 initialization and 267 regular molecular evaluations per seed. Mean elapsed times including export and validation were 4.72, 4.24 and 7.23 seconds by target, with reported CUDA allocation peaks of 6.02, 7.59 and 7.62 MiB. These timings exclude offline alignment and geometry-head inference. One initial concurrent CUDA trial was wall-limited at 469 evaluations. The complete single-process replay provides the results above. [Fixed-mask assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/independent-assessment/original-replay.json) · [First attempts](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/independent-assessment/original.json) · [Archived classical context](PROTEINLAB_CASP_LEARNED_GEOMETRY.md#matched-accuracy)

On the sealed v6 archive, an exploratory selector using the minimum combined score returned 83.15, 84.09 and 84.20 mean GDT-TS. Those models realized every admitted long-range learned pair under 12 Å. The deployed consensus selector achieved mean counts of 10.67/42, 60/60 and 22/49. This identifies a selection loss after generation and leaves the primary consensus results in the table. [Selection diagnostic](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/independent-assessment/original-replay-min-objective.json)

## Preregistered two-domain follow-up

The exact masks, seeds, comparison and selection rule were frozen before either experimental structure was opened. The two arms used identical probability packets, CPU device, fragment library, search and assessment. All 12 runs used 512 evaluations and all selected models passed independent chemical and hard-steric checks. Each input packet used a bounded query-specific UniRef retrieval. The follow-up is prospective to this initializer experiment on retrospective CASP domains. The modern model and database may include information from after the historical prediction deadlines. Training membership has not been verified. [Frozen validation policy](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-pair-embedding-audit-v1/validation-policy.json) · [Per-run assessment](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/independent-assessment/followup-cpu.json)

| Target | Effective MSA depth | Score-only selected | Embedding selected | Score-only best retained | Embedding best retained | Mean elapsed, score-only / embedding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T0816-D1 | 7.00 | 27.94 | **50.00** | 32.23 | 69.85 | 6.09 s / 7.91 s |
| T0892-D2 | 436.81 | 18.94 | **38.86** | 21.89 | 39.01 | 10.40 s / 11.90 s |
| Equal-target mean | | 23.44 | **44.43** | 27.06 | 54.43 | |

In a retrospective diagnostic on the follow-up archives, minimum-objective selection averaged 45.20 GDT-TS versus 44.43 for consensus. The gain of 0.77 on the two fresh targets was smaller than the original panel's 17.47. Hybrid v6 uses its prespecified consensus selection. [Follow-up selection diagnostic](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/independent-assessment/followup-cpu-min-objective.json)

The bounded distance and orientation cleanup alone raised original-panel means from 28.65 to 31.56 in a controlled pilot. Metric embedding produced the larger gain. A separate CUDA and CPU scoring-overlap probe found no consistent throughput improvement. The staged application passed the API, CPU and CUDA worker, artifact checksum, PDF and migration rollback checks in isolated database schemas. [Local geometry audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-holdout-geometry-audit-v1/REPORT.md) · [CUDA overlap probe](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-v5-score-overlap-v1/REPORT.md) · [CUDA worker verification](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/worker-cuda-verification.json)

After migration 0018 the managed CUDA worker completed T1152-D1 and T0892-D2 at 512 evaluations, with valid saved backbones, verified download hashes and PDF reports. T1152-D1's independent reference was ready. T0892-D2 exercised distribution guidance above the independent reference provider's 50-residue cap. The E: index now also serves the two preregistered follow-up packets. [Managed verification](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-embedding-v6/live-v6.json) · [Follow-up packet receipts](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-prospective-learned-inputs-v1/ready-packets.json)

## Time and space

For N residues and I stress iterations, the bootstrap's distance embedding costs O(N³ + I·N²) time and O(N²) memory. For K active backbone clearance entries, the reused projection solver takes O(N³ + K·N²) time per trial and O(N² + K·N) working memory. Its worst case is O(N⁴) time and O(N³) memory per trial. That case occurs when K scales quadratically. For P retained learned pairs, the torsion cleanup evaluates O(N² + P) interactions per trial with O(N² + P) memory, including the dense hard-steric check. The cumulative torque pass is O(N). The local optimizer limits its history to six steps. Runtime and memory measurements apply to the specified hardware, budgets and inputs.
