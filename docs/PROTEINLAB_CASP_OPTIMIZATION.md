# ProteinLab-CASP numerical optimization

## Version 2 execution

Migration `0014_enable_casp_parallel` enables `casp-backbone-v2` for both algorithm entries and keeps the first implementation in the Python registry for replay. New runs record the coordinate method in their saved input and result provenance. The enabled workflow builds geometry with a NumPy prefix scan and scores it with the requested NumPy or CUDA backend. The catalogue and worker now accept CASP sequences through 128 residues. A 128-residue API submission completed and exposed all 128 residues in saved analysis. Independent AI reference retrieval retains its 50-residue limit.

### Sparse steric scoring

CPU scoring at 46 residues and above uses exact sweep-and-prune. Sort backbone atoms on the coordinate axis with greatest span, find candidates inside a conservative projection radius, and apply the same covalent exclusions, hard Cordero cutoffs and soft Bondi/WCA formula. The code preserves the dense pair summation convention. The safety margin covers rounding around the projection and contact cutoffs. Shorter CPU inputs and CUDA use dense sterics.

The persistent steric topology shrank from 518,400 to 30,920 bytes at 46 residues and from 2,822,400 to 71,240 bytes at 106. The sparse index uses O(N) persistent space for a chain with a fixed local bond exclusion radius. With M candidate pairs along the sorted projection axis, the sweep uses O(N log N + M) work before sorting the active pair ranks. M can approach O(N²), and other coarse pair terms still have quadratic components. The existing atomic packing kernel continues to update only pairs incident to a moved residue.

Six matched 129-evaluation synthetic searches produced bitwise-identical selected and archived structures, untimed traces, and acceptance and invalid counts. In a repeated process-CPU-time benchmark, the steric kernel ran 4.19–22.17× faster. Whole scoring at batches of 16 and 32 ran 2.19–3.19× faster. The 46-residue single-candidate whole-score cell was 0.89×. A separate CUDA comparison found a maximum CPU/CUDA term difference of 1.71 × 10⁻¹³, with dense CUDA faster than sparse CPU at batches of 32 for all three sampled lengths.

### Affine-prefix backbone construction

Each peptide step creates a local rotation and translation from the existing fixed trans bond geometry and supplied torsion angles. Compose adjacent step transforms in a balanced tree and propagate their inclusive prefixes. All three backbone main-chain atoms and their local carbonyl and centroid coordinates follow from those frames. This uses O(BN) work and temporary space with logarithmic composition depth for batch size B and length N. The serial builder uses linear depth. CUDA geometry is available in the direct engine API for diagnostics. CPU prefix construction coupled to the existing CUDA scorer was faster than on-device construction in the three observed folding replays. [Parallel internal-to-Cartesian coordinate conversion](https://pubmed.ncbi.nlm.nih.gov/32686852/)

Across 12 synthetic length and batch cells, the maximum coordinate difference from the sequential builder was 2.46 × 10⁻¹¹ Å and the maximum finite score-term difference was 9.01 × 10⁻¹² in reduced units. Exact arithmetic equivalence does not imply bitwise equivalence when the composition order changes.

The three frozen-target replays use seed 164297, the same biological inputs and 512 total evaluations per run. Each ratio is wall time for sequential geometry divided by wall time for CPU prefix geometry at the stated scoring device. The faster first CUDA comparison includes runtime initialization effects. Native workloads were active, so these are workload observations on this host.

| Target | Residues | CPU scoring | CUDA scoring | Selected PDB |
| --- | ---: | ---: | ---: | --- |
| T1152-D1 | 46 | 1.16× | 3.61× | Identical |
| T1006-D1 | 77 | 1.50× | 1.56× | Identical |
| T0815-D1 | 106 | 1.33× | 2.26× | Identical |

The 77- and 106-residue runs also reproduced every retained PDB and the acceptance and invalid counts. The intermediate trajectory and archive differed at 46 residues. The version boundary preserves the sequential geometry path for replay. [Coordinate benchmark script](../scripts/benchmark_casp_coordinates.py) · [Frozen folding protocol](../scripts/proteinlab_casp_panel_v1.json)

## Accuracy diagnostics

- The released-code replay reconstructed all 1,288 valid sampled backbones and every archive decision. The 41.85 GDT-TS T1152 frame was rejected at admission. Its nonbonded oxygen pair at 1.764 Å contributed 93% of its WCA term, and its torsions had eight Ramachandran outliers. Compactness ranking raised selected GDT-TS from 29.35 to 32.61 on development and lowered GDT-TS on both reused hold-outs. The full-pool hold-out maxima averaged 24.59.
- A reference-free local correction nominated compact frames with dominant steric pairs and tested at most 20 objective calls per parent, a 12° per-axis bound and a 0.75 Å anchored Cα RMSD limit. Only the development target supplied eligible nominees in this trace set. The tested candidate at archive replay row 272 reduced WCA from 626.68 to 141.64 and changed GDT-TS from 32.07 to 32.61. The three other candidates retained their parent structures, including the 41.85 frame.
- In the exact-target ESMFold-assisted development control, replacing block proposals with bounded pivots toward selected large distance violations made the structures more compact but lowered mean selected GDT-TS from 34.06 to 31.34 over three matched 448-call trajectories. These scores measure AI target-guided reconstruction.
- The pre-CASP 3W5X homolog covers 72/77 T1006 residues at 34.7% sequence identity. A separate template-assisted pilot seeded four of eight temperature slots with projected torsions and imposed homolog Cα contact distances. On matched 512-evaluation runs, mean selected GDT-TS fell from 27.05 to 21.64, while mean Cα RMSD decreased from 28.34 to 14.80 Å. The archival RosettaCM result used a different modeling and refinement protocol. [Homolog and VALL provenance](PROTEINLAB_CASP_RESOURCES.md)

The accuracy experiments were sealed on E: before experimental scoring. They identify limitations in candidate generation and selection. The production profile uses the verified numerical changes and retains the existing sampling and selection policy.

## Evidence on E:

| Directory under `/mnt/proteinlab-ssd/.local/evidence/` | Receipt |
| --- | --- |
| `proteinlab-casp-sparse-steric-v1` | `pass2_cpu_time.json`, SHA-256 `bedd53d8bf77236014db632eb400a17ac74809132f703271a44625579d80e66a` |
| `proteinlab-casp-parallel-geometry-v1` | `fold-replays.json`, SHA-256 `09c7ee424cf787f4df2f8c40223cbec39932bc27b3e6e7fc10ea40fb184ee0bd` |
| `proteinlab-casp-selection-replay-v1` | `REPORT.md`, SHA-256 `f165219a9f21c106c17452deeeb81507a4deab30bda2690a7244087b5465aecb` |
| `proteinlab-casp-soft-repair-constrained-v1` | `accuracy.json`, SHA-256 `d6aa1996282cbc61441cedd10498dda872f1aa394b6f90223554180a6045ebc1` |
| `proteinlab-casp-guide-pivots-v1` | `scores.json`, SHA-256 `879e03649684b82b0fdd6edfc240b999f48df1c664e9ec2cb51a7b89704ed35f` |
| `proteinlab-casp-homolog-pilot-v1` | `scores.json`, SHA-256 `a931a937d6d31251834eabfb5ce300bdc1831cdf0aae51edaea3c772902810d6` |
| `proteinlab-casp-parallel-geometry-v1` | `live-smoke.json`, SHA-256 `50d533a901e3bf6bdd87d18a57ab7199c6c5ac720633be9f1f168541c9d6a9a5` |

## Shared CPU Cartesian distance scratch

The coarse CPU scorer now gathers Cartesian components separately for dense backbone sterics, Miyazawa–Jernigan contacts, electrostatics and distance restraints. It also uses the componentwise calculation for the Cα hydrogen-bond eligibility gate. The path squares a fresh FP64 delta array in place, then accumulates x², y² and z² left to right before taking the square root. Pair-major indexed layout, cutoff comparisons and every downstream reduction retain their original behavior. The CPU sparse-steric and CUDA paths use their existing implementations. For `B` candidates and `P` pair slots, the distance calculation still uses `O(BP)` work and scratch. The change removes temporary three-component arrays and reduces memory traffic. [Frozen protocol and checksums](../.local/performance-next-v1/REPORT.md)

| Residues | Width-eight median scorer CPU time (ms) | Speedup | Peak traced allocation (MB) |
| --- | ---: | ---: | ---: |
| 35 | 6.75 → 3.62 | 1.87× | 4.73 → 2.63 |
| 77 | 5.29 → 3.83 | 1.38× | 2.93 → 1.28 |
| 98 | 7.66 → 5.45 | 1.40× | 4.27 → 1.79 |
| 128 | 11.19 → 6.95 | 1.61× | 4.64 → 2.59 |

All 72 frozen synthetic score arrays matched bitwise. The cases cover three widths and six coordinate layouts or conditions, including strided coordinates, coincident inputs and nonfinite inputs. Eleven alternated timing repeats per arm used one thread. An additional 24 reparsed, SHA-pinned ubiquitin and CASP archive structures gave the same score arrays. Whole-scorer speedups on the three archive batches were 1.35×, 1.10× and 1.42×. Traced allocation describes the scorer's working memory within the measured call. [Synthetic measurements](../.local/performance-next-v1/final-distance-results.json) · [Archive measurements](../.local/performance-next-v1/archive-distance-results.json)

The same-device whole-fold replay covered SUMO1 and acylphosphatase, Classical and learned-guided Hybrid, three seeds, eight trajectories and 512 calls. All 24 paired folds matched the complete scored arrays, archive offers and decisions, untimed trace, evaluation ledgers, and selected and ordered retained PDB hashes. All 1,200 before-and-after models passed fixed-valence and dense hard-distance checks. Median paired whole-fold wall speedups on CPU were 1.17× Classical and 1.03× Hybrid. The corresponding scorer-only speedups were 1.30× and 1.27×. CUDA runs verified behavioral parity. Their timing includes host activity during native dataset preparation and does not establish a CUDA speedup. All 112 tests passed with SciPy and CUDA available. [CPU replays](../.local/performance-next-v1/whole-fold-cpu.json) · [CUDA replays](../.local/performance-next-v1/whole-fold-cuda.json) · [Regression log](../.local/performance-next-v1/regression.log)

### CUDA distance fusion feasibility

Two CUDA prototypes computed indexed distances and the broadcast Cα hydrogen-bond cutoff without materializing three-component temporaries. On the local RTX A500 Laptop GPU with CuPy 14.2.0 and CUDA 12.9, both used explicit rounded FP64 arithmetic for their measured reduction orders. The probe matched 12,916,890 primitive distances and 96 full score arrays bitwise. It covered widths 1, 8, 32 and 64, lengths 35–128, mixed exponents, nonfinite scoring fixtures, reversed and Fortran layouts, and strict cutoff values within one ULP. Median host-input whole-scorer speedups at width 32 were 1.82–1.91×. The 128-residue width-eight cell varied between paired measurement sets. [Frozen protocol and measurements](../.local/gpu-distance-v1/protocol.md) · [CUDA results](../.local/gpu-distance-v1/results.json)

At width 32, the indexed-only kernel accounted for most of the measured gain. The isolated 77-residue whole scorer took 70.11 ms stock, 39.77 ms with indexed fusion and 68.86 ms with only the H-bond cutoff fused. The 128-residue equivalents were 188.77, 103.79 and 185.59 ms. Peak scorer-pool reservation fell in the shorter tested batches and rose in the 128-residue batches. [Isolated component measurements](../.local/gpu-distance-v1/isolation.json)

CuPy's indexed reduction changed from `(x² + y²) + z²` to `(x² + z²) + y²` with `CUPY_ACCELERATORS` empty. About 4,081 of 38,024 mixed-exponent distances then differed by at least one rounded bit for the default-order kernel. Exact CUDA integration needs a proven reduction policy for each supported execution path and subsequent same-device trajectory parity. This remains a feasibility result. [Alternate-accelerator check](../.local/gpu-distance-v1/alternate-order.log)

The default-accelerator indexed-only prototype then replayed all 24 paired 512-call CUDA folds at widths 8 and 32, on SUMO1 and acylphosphatase in both Classical and direct Hybrid modes. All 600 selected and ordered retained PDB hashes matched across arms, as did evaluated arrays, archive offers and timing-independent fold statistics. All 1,200 before-and-after models passed the fixed-valence and dense hard-distance checks. The width-eight median paired whole-fold speedup was 1.55× Classical and 1.07× Hybrid. Width 32 gave 1.54× and 1.10×. Scorer-pool reservation fell from 7.59–7.61 MiB to 5.31–7.08 MiB at width eight, and from 30.36–30.45 MiB to 22.64–28.31 MiB at width 32. These are results for one installed GPU and reduction policy. The live CUDA scorer continues to use its verified existing implementation. [Width-eight trajectory replay](../.local/gpu-distance-v1/trajectory-8.json) · [Width-32 trajectory replay](../.local/gpu-distance-v1/trajectory-32.json)

### Qualified CUDA indexed distances

The ordinary Python entry point now accepts `fold(..., fuse_cuda_distances=True)` for the measured indexed-distance kernel. The scorer first qualifies the active device, CuPy and CUDA versions, and reduction policy using 1,625,088 FP64 comparisons that include mixed magnitudes and noncontiguous arrays. Fresh CuPy 14.2.0/CUDA 12.9 processes with default CUB or with `CUPY_ACCELERATORS=''` qualified `xyz` and `xzy` summation orders respectively. Each policy passed 96 additional complete score fixtures. A changed device or accelerator state disables the kernel for that scorer. Invalid array layout and unqualified runtime cases use the existing dense CuPy calculation. The result records the active order, status and fused and dense dispatch counts. The research flag defaults off. [Qualification results and fallback witnesses](../.local/gpu-distance-portable-v1/REPORT.md)

| Fresh CuPy process | Trajectories and coordinates | Median paired Classical wall speedup | Median paired Hybrid wall speedup |
| --- | --- | ---: | ---: |
| Default CUB | 8, prefix CPU | 1.22× | 1.05× |
| Accelerators disabled | 8, prefix CPU | 1.31× | 1.10× |
| Default CUB | 32, prefix CUDA | 1.46× | 1.57× |
| Accelerators disabled | 32, prefix CUDA | 1.44× | 1.12× |

All 32 paired folds charged 512 calls. Both policies reproduced each device policy's dense baseline across all 800 selected and ordered retained PDB hashes, complete evaluated arrays, archive offers and untimed traces. All 1,600 before-and-after models passed covalent and dense hard-distance checks. The eight-trajectory cases used three seeds per target and mode. The 32-trajectory cases used one seed per target and mode. Timings include per-scorer qualification. The observed qualification costs ranged from 94 to 241 ms in the pilot. Reserved scorer-pool memory fell from about 7.6 to 5.3–7.1 MiB at width eight and from about 30.1 to 22.4–28.0 MiB at width 32. These figures describe the tested RTX A500 Laptop GPU with the measured runtime. [CUB trajectories](../.local/gpu-distance-portable-v1/integrated-default.json) · [Unaccelerated trajectories](../.local/gpu-distance-portable-v1/integrated-empty.json)

The final wiring also reproduced eight additional CPU-coordinate and CUDA-coordinate pairs across the two policies. All 112 Python tests passed. The CUDA fixture verified that an observed mid-run policy change routes later calls through dense scoring with identical values. [Final CUB replay](../.local/gpu-distance-portable-v1/final-smoke-default.json) · [Final unaccelerated replay](../.local/gpu-distance-portable-v1/final-smoke-empty.json) · [Regression log](../.local/gpu-distance-portable-v1/final-regression.log)

### CPU prefix pruning and CUDA hydrogen-bond fusion

The CPU prefix prototype skipped unused outer-scan rotation products while preserving all translation prefixes and every internal scan tree. Coordinates and score terms matched bitwise in 24 fixture cells with four layouts or value conditions per cell. Real archive batches sped up by 1.05–1.07× in geometry alone and 1.03×, 1.03× and 0.99× for geometry plus scoring. The result missed the frozen 1.15× geometry gate. The prefix code was kept as the numerical control. [CPU protocol and measurements](../.local/kernel-next-v1/REPORT.md#affine-prefix-rotation-pruning)

The CUDA prototype moved the DSSP donor–acceptor gate and four atom-pair norms into a single FP64 kernel. It keeps the existing virtual-hydrogen construction, the strict 9 Å Cα cutoff, sequence exclusions, singularity gate, score clamp and strict energy threshold. The CuPy norm oracle for the hydrogen-bond path computes `(x² + z²) + y²` in both tested policies. Explicit round-to-nearest operations preserve that order. The original pair layout feeds the existing two-acceptor partition and final sum. For `B` candidates, `D` donors, `N` acceptors and `K` eligible triples, work remains `O(BDN)` and the kernel computes four norms only for `K`. Dense output and partition retain `O(BDN)` scratch. Fusion removes intermediate vector and norm buffers. [CUDA protocol and implementation](../.local/kernel-next-v1/hbond-protocol.md) · [Feasibility receipts](../.local/kernel-next-v1/REPORT.md#cuda-dssp-pair-fusion)

| Residues | CUB width 1 | CUB width 32 | Empty accelerator list width 1 | Empty accelerator list width 32 |
| ---: | ---: | ---: | ---: | ---: |
| 35 | 1.24× | 1.21× | 1.16× | 1.26× |
| 77 | 1.18× | 1.40× | 1.14× | 1.39× |
| 98 | 1.33× | 1.41× | 1.21× | 1.41× |
| 128 | 1.21× | 1.41× | 1.21× | 1.43× |

The table compares the combined prototype with qualified indexed-distance fusion alone. In each fresh CuPy policy, 8,291,856 pair score and invalidity cells and 90 complete score fixtures matched bitwise, including 24 archived structures. Additional strict-boundary tests covered Cα and energy values immediately below, at and above their thresholds. At length 128 and width 32 with CUB, whole scoring fell from 101.13 to 71.51 ms, the H-bond component fell from 46.15 to 17.38 ms, and reserved scoring-pool memory fell from 46.97 to 16.27 MB. Context and persistent device arrays are outside that allocator measurement. These tests measure scorer feasibility. Whole-fold replay measures the effect on numerical trajectories and wall time. [Per-policy fixtures and timing](../.local/kernel-next-v1/REPORT.md#cuda-dssp-pair-fusion) · [Evidence hashes](../.local/kernel-next-v1/sha256sums.txt)

The qualified research path is available as `fold(..., fuse_cuda_hbond=True)`. It can be combined with `fuse_cuda_distances=True`. On initialization it checks the CUDA/CuPy signature and compares strict-boundary, strided and nonfinite fixtures against dense CuPy. Both kernels qualify independently. An unsupported shape, a failed qualification or a changed device or reduction policy routes affected work through dense CuPy. Provenance records the qualification status and the actual fused and dense chunk counts. The option defaults off. [Frozen full-fold replay protocol](../.local/kernel-next-v1/integration-protocol.md)

| Fresh CuPy policy | Trajectories and coordinates | Median paired scorer speedup | Median paired wall speedup | Median reserved scorer pool (MB) |
| --- | --- | ---: | ---: | ---: |
| CUB | 8, prefix CPU | 1.16× | 1.04× | 5.69 → 2.86 |
| CUB | 32, prefix CUDA | 1.15× | 1.02× | 21.87 → 11.19 |
| Empty accelerator list | 8, prefix CPU | 1.26× | 1.05× | 5.69 → 2.86 |
| Empty accelerator list | 32, prefix CUDA | 1.06× | 0.98× | 21.87 → 11.19 |

The table compares indexed fusion alone with both kernels during whole folds. The 16 conditions each ran dense, indexed and both at seed 164297 and 512 actual calls. They cover Classical 1FNA and 2HI3 and learned-distribution Hybrid ubiquitin and villin. Within each policy, all 48 folds agreed on the exact evaluated arrays, score components, archive offers and decisions, untimed traces, charged work and 1,200 selected and ordered retained PDB hashes. Every reparsed PDB passed the independent dense hard-clearance check, with 0.02844 Å as the minimum margin. Width 64 and 128 residues also matched indexed-only scoring in three layout and value cases per policy. The focused 32 tests passed in both policies. The wall timings include qualification and are single-seed observations. [CUB replay](../.local/kernel-next-v1/integrated-hbond-default.json) · [Unaccelerated replay](../.local/kernel-next-v1/integrated-hbond-empty.json) · [Operations and memory](../.local/kernel-next-v1/integration-summary.json) · [Source and evidence checksums](../.local/kernel-next-v1/integration-sha256sums.txt)

All 113 tracked Python tests passed with SciPy and CUDA available. Ruff lint, format and Git whitespace checks passed for the implementation. [Full regression log](../.local/kernel-next-v1/full-regression.log)

### Direct Hybrid initialization on CPU

The single-thread ubiquitin and villin profile put most direct Hybrid initialization time in torsion cleanup and anchor projection. Initial learned Cβ assembly took under 30 ms on both masks. The first prototype kept dense distances and restricted WCA powers to active pairs. The second reused conservative sweep-and-prune to bound both WCA and hard sterics. It kept the original FP64 reduction order. Both preserved every evaluated angle, loss, gradient, clearance and returned seed in 200 cleanup comparisons and passed 90 cutoff and coincident-geometry cases. [Profile, frozen protocol and exactness](../.local/hybrid-initialization-next-v1/result.md)

| CPU case | Dense median (s) | Masked WCA median (s) | Sweep median (s) |
| --- | ---: | ---: | ---: |
| Ubiquitin direct bootstrap, seven repeats | 2.009 | 1.793 | 1.694 |
| Villin direct bootstrap, seven repeats | 0.664 | 0.723 | 0.676 |
| Ubiquitin ordinary Hybrid fold, three seeds | 3.701 | — | 3.007 |
| Villin ordinary Hybrid fold, three seeds | 1.379 | — | 1.390 |

All six 512-call whole-fold pairs reproduced evaluated arrays, archive decisions, untimed traces, objective charges and all 150 selected and retained PDB hashes per arm. Every emitted backbone passed independent hard-clearance and geometry checks. The sweep reduced median distance candidates from 45,000 to 9,469 on ubiquitin and from 9,248 to 2,510 on villin. For `L` residues, `D` dense pairs, `Q` projected pairs and `K` admitted pairs, it uses `O(L log L + Q + K log K + D)` work and `O(D + Q)` scratch, including the original dense reduction buffer. In coincident-geometry tests the installed NumPy allocator measurements grew by 45–47%. The mask-only prototype missed the bootstrap timing gate. The sweep passed that gate and missed the separate integration conditions for villin whole-fold runtime and worst-case scratch. The engine keeps dense cleanup. All 13 existing anchor, bridge and pair-geometry checks passed. [Timing and memory receipts](../.local/hybrid-initialization-next-v1/final.sha256)
