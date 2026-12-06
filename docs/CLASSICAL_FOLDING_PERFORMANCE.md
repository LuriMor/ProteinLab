# Classical folding performance

## Execution changes

- Rosetta v3 prepares the query once, runs one original `AbinitioRelax -nstruct 1` process per decoy, then applies the same lowest-final-REF2015 selection rule. The scientific defaults remain ten trajectories, cycle multiplier 10, and FastRelax on every successful trajectory. Each decoy has an isolated directory and a seed determined by its index, independent of scheduling. The first decoy keeps the original native seed. Later seeds are independent of the old serial PRNG state, so migration 0016 pins a new opt-in version. The existing serial path also benefits from exact preparation caching.
- The coordinator bounds Rosetta concurrency by the requested decoy count, affinity, cgroup CPU quota, and available memory. It reserves 1 GiB for other work and budgets 768 MiB per fold process based on observed folding peaks below 560 MiB per child. The default ceiling is eight. `PROTEINLAB_NATIVE_WORKERS` can override that ceiling for a deployment or benchmark. One coordinator owns progress updates and deadline/cancellation checks. It waits for child cleanup on cancellation, timeout, or execution failure.
- PSIPRED and fragment outputs have a shared E:-backed cache at `/mnt/proteinlab-ssd/.local/native-preparation-cache`. Keys include sequence and exact preparation inputs, including the installed predictor and picker dependencies, VALL, and the donor exclusion file. Per-key locks, atomic publication, shape validation, and payload hashes guard reuse. RosettaCM uses the same preparation cache. ProteinLab-CASP's existing cache and profile policy are independent. Its native single-sequence PSIPRED fallback can reuse compatible outputs.
- Rosetta v3 stages a shared 9-mer file containing exactly the first 25 fragments in the native order. The picker retains its original 200-candidate ranking and writes the full cache entry, which remains usable by RosettaCM. A real 1UAO same-seed fixed-input replay compressed the fold input from 162,496 to 20,396 bytes and produced an identical native PDB and score terms, with only the scorefile elapsed-time field varying.
- QUARK already ran independent searches concurrently. `PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES` can bound those searches without changing seeds or ensemble size. A multi-search run now validates and expands sequence fragments and the native statistical tables once, then each search receives an isolated copy of the same bytes. The native search, clustering, and refinement remain in their original order. Persistent QUARK profile caching would require sealing the full native profile and donor-selection dependency set.
- The installed Rosetta build reports no threading/MPI extras. Using additional internal fragment-picker threads requires a different build and exact fragment-ranking parity checks, as described by [RosettaCommons](https://docs.rosettacommons.org/docs/latest/application_documentation/utilities/app-fragment-picker). A persistent parsed VALL service would keep roughly 3 GiB resident. The exact output cache removes its load and scan entirely for repeat inputs. Cold novel sequences still use the stock picker.

## Measurements

The benchmark harness accepts `--rosetta-parallel` for v3. Omit it for the serial v2 control. Use the same frozen protocol, sequence, seed, and budgets for both, and record the effective worker count from the result. Its separate `score` command compares the saved winner with a checksum-pinned experimental PDB using fixed Cα correspondence. The native trace intervals are whole seconds per child and can overlap. Wall time and sampled process-tree RSS/PSS come from the wrapper. Counts from Rosetta's trial counters describe centroid proposals and exclude packing and minimizer calls.

### Rosetta worker scaling

The 10-residue 1UAO replay used archived genuine fragments, seed 1111111, ten trajectories, multiplier 1 for the scaling experiment, and five FastRelax repeats per successful trajectory. Every v3 worker count produced byte-identical PDBs for all ten decoys in the same seed order and identical scores and centroid work (**151,199 trials**, **200 FastRelax repacks**). The selected v3 structure measured **0.35830 TM**, **77.50 GDT-TS**, and **2.899 Å Cα RMSD** against the first experimental model. A separate v2 serial replay on the same inputs took 86.62 s, logged 150,893 trials, and selected a model at **0.40271 TM**, **80.00 GDT-TS**, and **2.879 Å Cα RMSD**. Both versions produced the same first decoy.

| Requested workers | Effective workers | Fold wall (s) | CPU (s) | CPU / wall | Peak RSS (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 132.89 | 147.89 | 1.11 | 0.49 |
| 2 | 2 | 121.82 | 216.14 | 1.77 | 0.93 |
| 4 | 4 | 109.53 | 290.24 | 2.65 | 1.65 |
| 8 | 7 | 26.85 | 141.61 | 5.27 | 2.75 |
| 10 | 7 | 33.70 | 165.82 | 4.92 | 2.81 |
| 8 | 8 | 23.27 | 116.31 | 5.00 | 3.28 |
| 10 | 10 | 15.92 | 112.55 | 7.07 | 4.03 |

The first high-worker runs were capped at seven by the then-current memory estimate. The repeat with the final 768 MiB estimate reached eight and ten. These are observed speedups on a shared host with changing background load, not an isolated scaling curve. Eight is the default ceiling because it substantially improved elapsed time over one in this replay and left more capacity for overlapping work than ten.

### Full-budget Trp-cage replay

The 20-residue 1L2Y comparison used seed 1111111, ten trajectories, multiplier 10 and the existing native full-atom refinement budget. Both new runs used E: and an exact-target donor exclusion. Their fragment files matched the historical archive byte-for-byte. V3 logged 2,218,752 centroid trials versus 2,361,077 in the serial archive. ClassicAbinitio's unchanged early convergence checks account for differing realized counts under the new seed schedule. The first decoy matched the serial PDB byte-for-byte.

| E:-backed run | Total (s) | PSIPRED (s) | Fragment picking or reuse (s) | Fold + refine (s) | CPU (s) | Peak RSS / PSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 serial | 1,421.60 | 1.045 | 301.646 | 1,118.768 | 1,502.14 | 3.11 / 3.08 |
| V3 four workers, cold fragments | 507.78 | 0.019 | 274.276 | 233.407 | 1,133.44 | 3.13 / 3.02 |
| V3 four workers, cached fragments | 318.18 | 0.036 | 3.736 | 314.328 | 1,053.97 | 1.51 / 0.89 |

The worker totals include installation checks and result preparation. The two v3 arms produced byte-identical structures for all ten decoys. They were 2.80× and 4.47× faster than the recorded serial execution. The warm run spent longer in folding while still finishing sooner overall, so the total differences include changing host contention. Cache-hit savings are directly visible in the isolated preparation columns.

In the final four-worker cold run, median per-decoy native trace intervals were 4.5 s initialization, 65.5 s centroid sampling, and 8.5 s full-atom conversion, refinement, and native finalization. The FastRelax script accounts for 6.5 s of the last interval. Result export took 0.047 s. These are stage measurements for this target and host, with per-decoy intervals overlapping.

Against the experimental reference, the archived serial and v3 selected models were **0.23278 → 0.22342 TM**, **51.25 → 51.25 GDT-TS**, and **6.220 → 6.610 Å Cα RMSD**. Across the ten sampled decoys, the median GDT-TS was 51.25 for both and the best GDT-TS was 53.75 versus 61.25. Candidate quality changed with the seed schedule. A single retrospective target cannot establish general accuracy equivalence with v2. Moving the same v3 seeds between worker counts preserved exact outcomes in the scaling test.

### QUARK input preparation

A matched replay on archived 1L2Y fragments and the installed statistical tables supplied 38 files to each of five searches. All 190 outputs matched byte-for-byte. Timings are for preparing the inputs under concurrent host load, excluding validation hashing after both timed arms and scratch deletion. This test did not execute the full fold.

| Measured work | Original | Shared expansion |
| --- | ---: | ---: |
| Wall time | 94.15 s | 55.08 s |
| Process CPU time | 273.91 s | 64.90 s |
| Peak sampled process-tree RSS | 134.35 MB | 104.73 MB |

This is a 1.71× improvement for this stage. The optimized path holds one extra private expanded input set, about 166 MB on this replay. A native profile, fragment scan, REMC ensemble, SPICKER, and refinement still run at their original budgets.

A second control executed the original native searches with identical 1L2Y inputs and seed 0. At a reduced research-only budget of two searches × two cycles, native search wall time was 74.11 s with the original wrappers and 52.69 s with shared inputs. The 20 decompressed trajectory files, energy headers, 40 retained frames, and native parameter files matched byte-for-byte. Clustering and refinement were outside this control.

## Host observations

The archived and managed 20-residue runs took 316.09 s and 1,019.20 s on the application timers. The increase was about 178 s in preparation and 525 s inside `AbinitioRelax`. The latter accounts for about three quarters of the gap. The runs had different seeds, overlapped different workloads, and straddled the E: migration. Ten active native QUARK search processes were confirmed during the later time window through the retained benchmark receipts and process records. No per-core or thermal trace survives from the early run.

During the new observations, Windows used the Balanced plan with a 100% maximum configured processor state on AC and DC. Five Windows samples reported 80–90% processor utility and a 76% performance-limit counter. That counter does not identify the cause. WSL exposed neither per-core frequency nor throttle counters, and the Windows ACPI temperature read was denied. The latest visible firmware processor-limit event predated both December 6 executions. This evidence does not isolate thermal throttling.

Windows identified E: as a healthy USB mass-storage device. A read-only 64 MiB direct-read spot check on the mounted VALL reached 21.7 MB/s under concurrent work. A short loop-device sample during picker work showed 0–7.8% utilization and 5.9–9.2 ms read waits when requests were present. These were separate live spot checks and do not measure the historical runs or the physical device's sustained capacity. The new v2 replay and the older archive produced identical fragment files and first-decoy PDB. Rosetta's tracer reported 135 s for that first decoy on the current loaded host versus 20 s in the archive. This demonstrates a large runtime change for identical scientific work. It leaves the respective contributions of scheduling, power limits, and storage unresolved.

## Deployment

Migration 0016 registers v3 as an explicit opt-in alongside the v2 default. Both matched targets selected a lower-TM model with the new seed schedule, so the serial profile stays the default pending a broader accuracy comparison. Opt in per run by submitting `implementation_version: "rosetta-3.15-abrelax-v3"` to the existing run endpoint, or use the benchmark flag. The existing API, worker deadline, reference queue, independent elapsed timer, result PDB and canonical exports continue through their normal entry points.

Validation covered 48 focused tests, including E:-cache invalidation, native child cleanup, and an isolated PostgreSQL migration round trip. A separate isolated API/worker smoke used two real Rosetta decoys at multiplier 1, validated all three downloaded artifacts by checksum, and confirmed same-run reuse.
