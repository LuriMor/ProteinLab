# ProteinLab-CASP CUDA scoring

The search can score candidate batches using NumPy on CPU or CuPy on CUDA. Both calculate the same float64 terms from the existing versioned ProteinLab score data. Steric exclusion uses the Bondi and Cordero radii, sequence contacts use Miyazawa–Jernigan Table 3, and the angular prior uses the Top2018 counts. The electrostatic and hydrogen-bond terms use the existing screened point-charge and DSSP models. An optional Cα distance observation adds `0.5 * ((distance - target) / sigma)**2` in reduced units.

Geometry reconstruction, conformational proposals and candidate selection run on CPU. CUDA receives candidate coordinates and torsions in bounded batches, scores them on-device, and returns the reduced score components. The scoring representation omits solvent-accessible area and uses fixed trans peptide bonds. The score is a coarse search objective and its terms have no direct interpretation as physical free energies.

## WSL setup

The verified host runs WSL2 with an NVIDIA RTX A500 Laptop GPU, compute capability 8.6 and 4 GiB of VRAM. It uses Windows driver 596.58 and the CUDA 12.9 user-space runtime. The launcher installs the optional pinned Linux x86-64 wheels for the project's Python environment and puts the wheels, scratch and compilation caches in `/mnt/proteinlab-ssd/.local/casp-cuda`. The volume is the ext4 image on E:. A system CUDA Toolkit is unnecessary for this configuration. [CuPy installation](https://docs.cupy.dev/en/stable/install.html)

```bash
scripts/casp_cuda.sh --install
scripts/casp_cuda.sh .venv/bin/python scripts/benchmark_casp_energy.py
```

For a new managed app session, start with `scripts/casp_cuda.sh .venv/bin/python scripts/dev.py start` so its worker inherits the same runtime and cache paths. `auto` uses CuPy if its CUDA probe succeeds and otherwise uses NumPy. `cpu` explicitly selects NumPy. `cuda` reports an error if the optional runtime or GPU is unavailable. The first CUDA process may spend time compiling kernels. Subsequent processes can use the E: kernel cache.

## Cost and measurement

For a sequence of length N and B candidate structures, dense steric, contact, charge and hydrogen-bond traversal costs O(BN²). Ramachandran interpolation costs O(BN), and scoring R supplied restraints costs O(BR). Sequence-specific topology uses O(N²) persistent storage. Candidate and pair chunking limits live scoring intermediates to O(min(B, 64) × 8192) for supported sequence lengths. This reduces scratch memory while calculating the same eligible pairs. Geometry and torsion transfers carry O(BN) floats, and returning the six score components costs O(B).

The benchmark evaluates identical synthetic arrays on both devices, verifies each term at `rtol=atol=1e-12` and reports median warm latency, throughput and score differences. Timings include transfers and exclude candidate construction, device initialization and first-call compilation. The VRAM metric is the scorer's reserved scratch pool peak and excludes the CUDA context and persistent sequence-specific tables.

The verified WSL2 host completed all 12 synthetic cases, with a largest absolute per-term difference of `2.274 × 10⁻¹³` and a scoring scratch peak of 74.6 MiB. The table shows median CPU time divided by CUDA time. Values below 1 indicate lower CPU latency for that workload.

| Residues | 1 candidate | 8 candidates | 32 candidates | 64 candidates |
| ---: | ---: | ---: | ---: | ---: |
| 46 | 0.25× | 0.50× | 2.38× | 4.90× |
| 77 | 0.35× | 1.59× | 5.24× | 7.34× |
| 106 | 1.53× | 2.72× | 3.62× | 3.77× |

These measurements cover scoring on the tested host under concurrent WSL workloads. They leave folding speed and structural accuracy to the separate end-to-end benchmark. Full timings and memory readings are in `cpu-gpu.json` under the local E: evidence directory `.local/evidence/proteinlab-casp-energy-v1/`, SHA-256 `7cd7fab82ff9c41096d94737399006852b37499c258204ecb4e036753e48eeea`.
