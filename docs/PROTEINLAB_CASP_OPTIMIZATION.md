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
