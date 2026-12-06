# ProteinLab-CASP retrospective benchmark

## Protocol

The frozen panel uses T1152-D1 for development and T1006-D1 and T0815-D1 as retrospective hold-outs for the new engine. T1152-D1 and T1006-D1 are isolated CASP domain crops. T0815-D1 is the full released sequence. These were previously benchmarked with local native engines, so the split measures transfer to the designated targets under this protocol. CASP's original prediction inputs and assessment conditions differ.

Each classical cell uses eight seeded streams, an evaluation budget of 512 including any atomic evaluations and a 120-second modeling limit. The panel uses seeds 164297, 164298 and 164299. CPU and CUDA receive the same library, query, search settings and seeds. The 1,106-window frozen fragment slice comes from 1K43, 2A3D, 1H95 and 1TIU, all initially released by 2002. The coordinate files are modern revisions. Local close-homolog filtering is active. MSA, secondary-structure cache and target-specific AI input are disabled for the classical panel. The generic statistical energy assets are versioned modern resources. [Frozen protocol](../scripts/proteinlab_casp_panel_v1.json) · [Input resource inventory](PROTEINLAB_CASP_RESOURCES.md)

The fold worker receives sequence and modeling inputs. A separate scoring command opens the checksum-pinned experimental PDB only after selection and archive export. The evaluator requires full fixed Cα correspondence for the stated construct. It uses the independent TM-score program for GDT-TS on a 0–100 scale, US-align for TM-score and least-squares superposition for Cα RMSD. The best retained candidate is the post hoc maximum GDT-TS among the bounded archive, with TM-score breaking ties. The candidate archive is a subset of the scored proposals.

## Structural accuracy

| Target | Length | Designation | Seed 164297 selected GDT-TS | Best retained GDT-TS | Selected TM-score | Selected Cα RMSD (Å) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| T1152-D1 | 46 | Development | 29.35 | 32.61 | 0.22366 | 18.13 |
| T1006-D1 | 77 | Retrospective hold-out | 25.97 | 28.57 | 0.23679 | 26.81 |
| T0815-D1 | 106 | Retrospective hold-out | 16.27 | 18.87 | 0.16214 | 37.84 |

The primary seed passed fixed-backbone geometry validation on all targets. The selected Cα radii of gyration were 19.27, 28.69 and 40.96 Å, against experimental values of 9.19, 11.95 and 12.75 Å. The best retained candidates had smaller radii and higher GDT-TS, while still remaining overextended. This identifies a gap in both exploration and selection. Atomic packing for the primary T1152 run reported hard intersections and retained its backbone. The two longer targets exceeded the current atomic refinement length limit.

Across three seeds, selected and best-retained mean GDT-TS were 29.35 and 34.06 on T1152, 27.05 and 28.57 on T1006, and 16.59 and 17.93 on T0815. The equal-target held-out means were 21.82 selected and 23.25 best retained, below the initial 40-point goal. Every primary CPU and CUDA cell completed 512 evaluations with a valid backbone. Each of the nine device pairs produced byte-identical selected and retained PDB coordinates. Source checksum changes occurred between some device runs, so the timing comparison admits only pairs with matching code receipts.

## Device comparison

Seven CPU/CUDA pairs passed the complete source-checksum match after two pairs were replayed. Two primary pairs with differing source receipts were excluded from device timing. The runs used WSL2 and an NVIDIA RTX A500 Laptop GPU with 4 GiB VRAM. The table reports median paired CPU time divided by CUDA time. Concurrent native benchmark jobs shared the 20-thread host. The three matched development pairs ranged from 0.73× to 1.93× end to end. The observed ratios describe this host and workload.

| Target | Matched pairs | End-to-end ratio | Sampling-stage ratio |
| --- | ---: | ---: | ---: |
| T1152-D1 | 3 | 0.83× | 0.99× |
| T1006-D1 | 2 | 1.20× | 1.81× |
| T0815-D1 | 2 | 2.54× | 3.41× |

Across the primary runs, sampled process-tree peak RSS was 72.3–75.6 MiB for CPU and 317.9–344.6 MiB for CUDA. Peak PSS was 49.8–54.6 MiB and 272.5–323.2 MiB respectively. CUDA additionally reserved 6.02–7.62 MiB in the scoring scratch pool. The GPU figure excludes the context and persistent tables. Whole-process device memory was unavailable from the WSL probe. Primary coarse throughput was 15.5–143.5 evaluations/s on CPU and 42.3–158.7 evaluations/s on CUDA, measured over sampling and initialization. The timing receipts also record preparation, selection, refinement and full process elapsed time.

Each T1152 cell attempted 440 moves and accepted 294–322 depending on seed. Each longer-target cell attempted 504 moves. T1006 accepted 355–377 and T0815 accepted 78–422. Each cell retained 24 candidates. The counters describe the search workload and vary independently of the structural score.

## AI guidance

The matched T1152 development control compared Classical against AI-target-guided reconstruction at seed 164297. A sealed ESMFold v1 prediction of the exact 46-residue domain yielded 46 nonlocal distance restraints. Both runs used 448 coarse and 64 atomic evaluations. Guidance raised selected GDT-TS from 29.35 to 35.33 and best-retained GDT-TS from 32.61 to 39.13. End-to-end time was 6.41 s for Classical and 8.91 s with guidance. Neither atomic packing stage passed the hard-intersection audit. The single guided case supplies no independent held-out result. [ESMFold Atlas](https://esmatlas.com/) · [CUDA scoring microbenchmark](CASP_CUDA.md)

## Adaptive sampling ablation

The CPU control changes only adaptive proposal selection, using the same seed 164297, 512 evaluations and frozen inputs for each target. The eight streams started from seven distinct valid conformations on T1152 and five each on T1006 and T0815. Fixed move selection gave a higher selected score on two targets, while adaptive sampling gave a higher best-retained score on two. These single-seed comparisons show mixed effects.

| Target | Adaptive selected GDT-TS | Fixed selected GDT-TS | Adaptive best retained | Fixed best retained |
| --- | ---: | ---: | ---: | ---: |
| T1152-D1 | 29.35 | 28.26 | 32.61 | 30.98 |
| T1006-D1 | 25.97 | 28.57 | 28.57 | 30.52 |
| T0815-D1 | 16.27 | 16.98 | 18.87 | 17.22 |

## Context from existing predictors

| Target | Local Rosetta Abinitio GDT-TS | Other sealed local results | Top archived CASP model 1 | Published GDT-TS | Independently recomputed GDT-TS |
| --- | ---: | --- | --- | ---: | ---: |
| T1152-D1 | 33.70 | QUARK QE 62.50 | T1152TS461_1-D1, colabfold_human | 98.91 | 98.91 |
| T1006-D1 | 30.84 | RosettaCM 92.53 | T1006TS004_1-D1, YASARA | 99.03 | 99.03 |
| T0815-D1 | 21.93 |  | T0815TS184_1-D1, BAKER-ROSETTASERVER | 89.15 | 88.68 |

The local native engines used their original workload settings and different modeling inputs. The historical column shows the published top model-1 submission on each target and provides accuracy context. The CASP assessor uses LGA, while the local re-score uses the independent TM-score program. Their reported GDT-TS differed by 0.47 points on T0815-D1. [Native benchmark protocol and results](CASP_BENCHMARK.md) · [CASP15 T1152](https://predictioncenter.org/casp15/results.cgi?groups_id=&model=1&target=T1152-D1&view=tables) · [CASP13 T1006](https://predictioncenter.org/casp13/results.cgi?groups_id=&model=1&target=T1006-D1&view=tables) · [CASP11 T0815](https://predictioncenter.org/casp11/results.cgi?groups_id=&model=1&target=T0815-D1&view=tables) · [CASP11 trimmed prediction archive](https://predictioncenter.org/download_area/CASP11/predictions_trimmed_to_domains/T0815-D1.tar.gz)

## Reproduction and evidence

On the configured host, use a fresh E:-backed output directory. The key source inputs and validation executable hashes are pinned in the protocol. A checksum mismatch fails the score command. A negative control also rejected an AI guide for a held-out target before creating a run directory.

```bash
run=/mnt/proteinlab-ssd/.local/evidence/casp-replay/T1152-D1-cpu
cuda_run=/mnt/proteinlab-ssd/.local/evidence/casp-replay/T1152-D1-cuda
.venv/bin/python scripts/benchmark_proteinlab_casp.py fold \
  --target T1152-D1 --case classical-cpu --seed 164297 --output "$run"
.venv/bin/python scripts/benchmark_proteinlab_casp.py score --run "$run"
scripts/casp_cuda.sh .venv/bin/python scripts/benchmark_proteinlab_casp.py fold \
  --target T1152-D1 --case classical-cuda --seed 164297 --output "$cuda_run"
.venv/bin/python scripts/benchmark_proteinlab_casp.py score --run "$cuda_run"
.venv/bin/python scripts/benchmark_proteinlab_casp.py compare \
  --baseline classical-cpu --variant classical-cuda "$run" "$cuda_run"
```

The local evidence root is `/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-retrospective-v1`. Each run stores the sealed request, worker logs, sampled resource trace, timings, proposals and accepted moves, coarse and atomic evaluation counts, bounded archive and independent accuracy. `historical/scored.json` records original model and result-table hashes plus the local re-scores. `compactness.json` records the primary-seed radius diagnostic. [Benchmark commands](../scripts/benchmark_proteinlab_casp.py) · [CUDA runtime and scoring microbenchmark](CASP_CUDA.md)

| Evidence receipt | SHA-256 |
| --- | --- |
| `primary-summary.json` | `86a0455301349c84b49f0898cc73316b3b54a5bd706721b13b8bcf41ffe39ed8` |
| `primary-cpu-gpu.json` | `795de96a5036a8753e46b43e56b75c6e5162dbfe4b964088c4f5504afed2663f` |
| `verified-cpu-gpu.json` | `00d1bb9ad808d2938d94bf95df3f0b77fb929b5f9165373216b77b4480475ba9` |
| `adaptive-ablation.json` | `83eb0b04c2d5a3edc63eb822e24e3c327b0ee244e8b221e877fccc159c8d205d` |
| `development-guidance.json` | `9467f3905cecae6a47968f002f89d22885a4f3b3efca92f307758697ad8e6135` |
| `T1152-esmfold.json` | `3a61d57fec7989a1032de401a7a301aa368e7ccefc8b647fb3e23771e4377117` |
| `historical/scored.json` | `6199695dbbc5e0e48a792d70f850f9d375d457124fb0ff421147383c151e879f` |
