# ProteinLab-CASP

ProteinLab-CASP Classical and ProteinLab-CASP Hybrid are two configurations of the same Python fragment-assembly engine. Both accept a single unmodified amino-acid sequence of 4–128 standard residues. After applying the current database migrations, select either configuration in the sequence editor. The existing worker saves progress, objectives, chemical validation and PDB/mmCIF artifacts. The workspace can display backbone and eligible refined structures in Mol*, with optimizer, chemistry and comparison results. Independent AFDB and ESMFold reference retrieval uses the existing reference queue.

## Run options

- **Classical** uses experimental torsion fragments, an exact-query sequence profile when available, secondary-state guidance, and a reduced molecular objective. Classical v4 evaluates the most compact of 16 statistically supported local moves using the same molecular score and evaluation budget. [Matched sampling experiment](PROTEINLAB_CASP_ACCURACY.md#compacting-local-moves-in-classical-v4)
- **Hybrid** can use sparse Cα distances from an exact-sequence AI prediction. A run that uses those distances is labeled **AI target-guided reconstruction**. The saved receipt identifies the predictor and reference hash. Hybrid v3 also offers opt-in fitting of confident Cα anchors within the same evaluation budget. [Accuracy and guidance experiments](PROTEINLAB_CASP_ACCURACY.md) The comparison tab identifies agreement with the prediction that supplied restraints. The current provider covers up to 50 residues. If the reference fails, arrives after the bounded preparation wait, or yields no eligible contacts, the receipt records a classical fallback.
- **Compute device** defaults to automatic CUDA detection. Choose CPU for an explicit NumPy run or CUDA to require GPU execution. [CUDA setup and measurements](CASP_CUDA.md)
- The default budget is 2,048 objective evaluations and 120 seconds with 16 temperature slots. Preprocessing, sampling, selection and packing share the wall limit. Heavy-atom packing reserves up to one-eighth of the total evaluation budget on supported chains of at most 64 residues. Valid backbones remain available when packing cannot clear hard overlaps.

The numeric engine also runs directly from Python. Keep generated experiment files on the mounted scientific volume.

```python
from proteinlab.engine.casp.search import CaspConfig, fold
from proteinlab.engine.contracts import ExecutionBudget

outcome = fold(
    "NLYIQWLKDGGPSSGRPPPS",
    config=CaspConfig(device="cpu"),
    budget=ExecutionBudget(max_evaluations=2048, max_wall_ms=120_000),
    seed=918,
)
print(outcome.selected_objective.total, outcome.statistics)
```

## Input and search methods

1. **Prepare inputs.** Rank measured donor φ/ψ blocks by sequence or weighted-profile BLOSUM62. The optional local HH-suite library has seven experimental chains and generally supplies shallow coverage. The engine can read a cached exact-query A3M, which may supply deeper profiles. PSIPRED 4.1 contributes row-normalized secondary-state confidence for informed starts. The current code resolves optional inputs automatically, records their hashes and screens close fragment-donor matches. The local runtime installs, fragments, profile caches and temporary native preprocessing files live on E:. Reproduce a completed run with the optional data versions listed in its saved receipt. [Resource catalogue, data licensing and programmatic access](PROTEINLAB_CASP_RESOURCES.md)
2. **Explore.** Construct fixed-trans backbones in batches with the same covalent geometry and template centroid frames as the existing scalar builder. Seed separate random streams, initialize from extended, helical, secondary-guided and fragment-assembled backbones, and alternate local torsion updates, fragment proposals and cross-basin block recombination. The adaptive policy rewards useful and structurally novel accepted proposals, explores underused move classes and introduces recombination after stagnation. Neighbor exchanges mix temperature slots. Cooling, adaptive proposals and nonreversible block insertion make this an optimizer. Retained states do not represent equilibrium samples.
3. **Score.** Apply Bondi/WCA sterics with hard Cordero exclusion, Miyazawa–Jernigan Table 3 contacts, screened electrostatics, Top2018 Ramachandran probabilities and the DSSP backbone hydrogen-bond term. Components share the existing reduced-unit convention. Hybrid can add a Gaussian residual over sparse nonlocal Cα observations, filtered by site pLDDT and applicable PAE. The broad distance scale is an exploratory search parameter. The engine does not estimate a solvated free energy. [Terms, numerical parity and source references](CASP_CUDA.md)
4. **Select and refine.** Reserve the minimum-scoring candidate and admit alternatives by contact-pattern diversity, with aligned Cα RMSD for near-duplicate rejection. Rank the lower-energy archive half by energy and agreement across distinct starting lineages. The selected score and minimum sampled score are reported separately. Reconstruct and repack the selected backbone with source-pinned CCD connectivity and Richardson rotamers using the existing packing kernel. Publish refined heavy atoms only after the hard-overlap audit passes. Hydrogens are implicit. [QUARK fragment assembly](https://doi.org/10.1002/prot.24065) · [Rosetta fragment selection](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0023294) · [trRosetta restraint modeling](https://doi.org/10.1073/pnas.1914677117)

## Computational cost

Let N be chain length, B the number of live slots, E the attempted coarse evaluations, A the archive size (at most 24), R the number of supplied distance restraints, Fₘ the number of eligible donor windows of length m, and H the alignment depth admitted to the weighted profile (at most 256).

| Stage | Work and storage |
| --- | --- |
| Input preparation | Donor ranking costs O(∑ₘ (N−m+1) (Fₘm + Fₘ log Fₘ)) with the current stable full sort, plus donor sequence screening. Keep only three windows per start and width. Profile reweighting costs O(H²N) time and O(HN) storage. External predictor and alignment timings are reported separately in source receipts where available. |
| Backbone and coarse scoring | Building coordinates is O(E N) work with O(B N) candidate storage. Pair scoring costs O(E N²) in the worst case. Explicit restraints add O(E R), with O(R) storage. Sequence topology remains quadratic. Candidate and pair chunking bound live intermediates and accelerate operations without changing the eligible pair set. |
| Archive and selection | Contact signatures cost O(A N²) worst-case space. Admission scans up to A signatures per valid proposal. Consensus alignment costs O(A² N) and requires only per-candidate partial support. |
| Refinement | With M heavy atoms, the existing packing kernel stores a sequence-specific O(M²) pair topology and cache. A fixed-backbone one-residue update only recomputes pairs incident to that residue. Its score, validity checks and exported chemistry still have full-state costs. Packing reports its own call count and time. |

An ordinary torsion move can rotate a whole suffix. The implementation evaluates the complete coarse objective for each candidate. O(KN) interaction updates are valid for restricted moved atom sets or carefully defined rigid partitions, but general backbone fragment insertion, hydrogen-bond top-k changes and coupled rotations need additional accounting. Current improvements include batching, bounded scratch and retention, work-efficient prefix geometry and exact CPU steric culling. The CPU steric topology now uses linear persistent storage, while the full coarse objective retains quadratic terms. Pair chunking has been tested against untiled evaluation, and the CUDA implementation has been checked against NumPy and the existing scalar terms. Sparse restraints reduce storage for the supplied long-range observations. [Version 2 verification and performance measurements](PROTEINLAB_CASP_OPTIMIZATION.md)

## Evaluation and limits

The sealed retrospective panel uses independent fixed-correspondence TM-score GDT-TS, US-align TM-score and aligned Cα RMSD. It keeps native targets out of the predictor, scores experimental references separately, and reports the selected model and best **retained** candidate. The performance study retains only a bounded archive. A separate, untimed repeat recorded every chemically admissible coarse model for CPU seed 164297 before archive admission. The scorer opened the experimental structures after all coordinates were sealed. [Panel, controlled comparisons and historical results](PROTEINLAB_CASP_BENCHMARK.md)

| Target | Valid coarse models | Selected GDT-TS | Best retained | Best sampled |
| --- | ---: | ---: | ---: | ---: |
| T1152-D1 | 397 | 29.35 | 32.61 | 41.85 |
| T1006-D1 | 451 | 25.97 | 28.57 | 28.90 |
| T0815-D1 | 440 | 16.27 | 18.87 | 20.28 |

The development run reached 41.85 in an intermediate that the archive dropped. The hold-outs show much narrower gaps between the sampled and retained maxima. This separates loss during archive admission from limited exploration. Source scripts, input hashes and scores are in `/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-all-samples-v1/`. The `accuracy.json` SHA-256 is `54efd9e1399c64d4efe151575bad53e39a9adbfed7739ac3f1efcde4aa563e89`.

The development target T1152-D1 showed overextension. Native Cα radius of gyration was 9.19 Å, and the 448-call CPU control selected a 19.27 Å model on all three tested seeds. A separate matched diagnostic added the earlier globular-size pressure, with the same input fragments and seeds. Mean selected GDT-TS changed from 29.35 to 29.17, while mean best retained GDT-TS rose from 34.06 to 36.23. The evidence shows a selection gap as well as a sampling problem. The diagnostic prior is excluded from the default objective. [Published globular size relation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4052260/)

Scientific scope is small single-chain backbones. Experimental density, wide evolutionary coverage, orientation potentials, an independent learned contact model, explicit-solvent dynamics, and native accuracy at the requested 40/50 GDT-TS milestones remain outside the demonstrated results. Public MSA service submission and weights deployment are absent from automatic runtime preparation. Existing inputs, software terms and matched evaluation limits are described in the linked source catalogue.
