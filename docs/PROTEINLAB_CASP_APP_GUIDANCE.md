# ProteinLab-CASP Hybrid application parity

## Restored Drive-backed Hybrid, 2026-12-08

Hybrid v10 retains the v9 numerical method and defaults, but fails with `hybrid_guidance_unavailable` when requested learned guidance is missing, rejected or its indexed search preparation fails. Disabling learned geometry remains an explicit option; v9 snapshots and artifacts retain their historical behavior. Migration 0025 changes only the enabled catalogue. Historical fallback results now identify that mode visibly, with a current-version rerun action.

The original 76-residue distribution packet was rebuilt from the pinned 94,926,073-byte Rosetta Commons SavedModel and surviving conditioned alignment. TensorFlow CPU 2.21.0 reproduced the original packet SHA-256 `f247c99246571d7061b941ca6969dc26da7c211c10eab7f0535b2467bbd8b70d`. Model SHA-256 remains `5c3a845b42e6aef5b36e84216c5433b8f0cd7a7cb4931db43f7df9934e121498`. The 77-residue query was handled separately: its real terminal alanine was inserted into the query alignment column and homologs received gaps; no new homolog residues or structure coordinates were invented. Its cached, exact-sequence PSIPRED input was verified independently. The 77-residue packet hash is `c9f7d7e49621b88ae49259b5fb294eb3076ea0a156f7e2ef38714477855f5abf`.

All packets, alignments, SS2 files, fragment inputs and receipts were uploaded and anonymously downloaded through the checksum-verifying block reader. The [Drive runtime index](https://drive.google.com/file/d/1JwpORxTrepfYqI1fWYoPApp4AX_Obz6J/view) has SHA-256 `4a48a87681b849cb542c39e50d0c2f77c2114665852d2eed6b8d0408d219e5d6`. The [model backup](https://drive.google.com/file/d/14Qn-asUUeyTOR9vnGml89IECTz8P-5Gc/view) preserves the original published model. The active Hybrid mount uses a 16 MiB payload cache, separate from native scientific storage. `scripts/dev.py start` can restore it from the URL and pinned digest in `.env`; it stages its tiny pinned FUSE adapter and manifest in RAM. Ordinary cached folds do not load TensorFlow or its 1.6 GiB temporary runtime. Install the declared `fragment-metric` extra for SciPy; this host reuses an already-present pinned SciPy installation.

Fresh CPU folds were sealed before experimental assessment. Across seeds 164297–164299 at 512 charged evaluations, all three 76-residue predictions reproduced the preserved example PDB byte for byte: `6a55cadfd7a840523cf11aacd1f9c06da3eb2bb23ce168b13ad5f6b7fcbc9b41`. Against experimental 1UBQ A1–76, GDT-TS was 85.86, TM-score 0.86640, RMSD 1.291 Å and Cα lDDT 0.84340. The 77-residue variant scored GDT-TS 88.16–88.82, TM-score 0.87827–0.88206, RMSD 1.202–1.239 Å and Cα lDDT 0.86158–0.86176 on the first 76 residues; the extra residue is explicitly unassessed. These are retrospective controls, not proof of general accuracy on unseen proteins. [Experimental 1UBQ](https://www.rcsb.org/structure/1UBQ)

Ordinary app submissions used the streamed Drive inputs, existing entries and recorded seeds at the default 2,048 evaluations. Exact ubiquitin run `ae9764a2-2a10-42e2-99ee-0d2f0216248f` reproduced the example hash in 17.691 seconds. The user's 77-residue entry produced run `cb3e5568-5740-4c56-838d-a1a4093ec8e9` in 14.781 seconds, with 154 sparse pairs, learned initialization and broad-distance ranking. Compared with the same ESMFold reference, its TM-score rose from 0.16954 to 0.87459, RMSD fell from 16.694 to 1.488 Å, and Cα lDDT rose from 0.28574 to 0.85943. Both app exports passed the existing geometry validation. The old runs were preserved. End-to-end timings include cold Drive reads and preparation.

Local recovery evidence and frozen replays are in `/dev/shm/proteinlab-hybrid-recovery`; the six-run seal, experimental assessment and live app receipts are kept separate. The historical failure below remains as the record of the pre-recovery state.

## Current integration, 2026-12-08

Hybrid v9 is integrated into the main app through migration 0024, following the existing example and 400-residue reference migrations. Historical v8 catalogues and saved results remain available for inspection. New Hybrid requests default to eight trajectories, learned pair geometry and broad-distance ranking; prepared fragment fusion remains opt-in. The measurements below describe the original pre-drive-failure verification, not a fresh reproduction.

The original scientific drive is unavailable. Copies of the exact ubiquitin conditioned alignment (`f818c273`), secondary input (`b6ecf6da`) and empirical fragment bank (`92de7e64`) survive in the research checkout. The original learned distribution packet (`f247c992`) and pinned local model are still missing from checked surviving locations. Without that packet, v9 records an explicit Classical fallback; enabling the new defaults alone cannot reproduce the verified example. Exact replay must use recovered checksum-verified scientific inputs and compare a newly generated PDB with the preserved example, rather than reuse its saved result.


## Live post-integration verification, 2026-12-08

Applied migration `0024_enable_casp_guided_inputs` and reloaded only the idle managed API and worker. The app is ready. A genuinely new sequence-only submission, `589ca770-858a-4c36-9bda-644ac230a3e0`, used the exact 76-residue example sequence and seed `7996489839583849`; no cached result was reused. Its resolved v9 parameters exactly matched the preserved example: eight adaptive trajectories, learned pair geometry and broad-distance selection enabled, fusion/bridge/coordinate fitting disabled, automatic device and refinement enabled.

The run completed 2,048 evaluations in 6.984 seconds on CPU. It explicitly recorded `classical_fallback`: `Pair geometry index absent. Local trRosetta is unconfigured`. Its learned initialization and distance ranking were skipped. The exported PDB SHA-256 was `4dc051fbf5ed488ada45622940168310a4d75b07b70651fe85951622fba13e17`; the preserved example was `6a55cadfd7a840523cf11aacd1f9c06da3eb2bb23ce168b13ad5f6b7fcbc9b41`. Exact reproduction therefore **failed due to unavailable scientific inputs**, despite matching the algorithm version and controls. This result does not replace the verified example or its historical accuracy measurement.

Validation after the merge: 97 focused Python tests passed and two CUDA tests skipped because the local runtime lacks CuPy. Frontend production build, generated contract check, scoped Ruff and Git whitespace checks passed. Live Chromium verified the default guidance controls, eight trajectories, stored v9 identity and the explicit missing-input reason, with zero page errors. Isolated migration downgrade/re-upgrade preserved a saved v9 snapshot and restored the appropriate enabled version each time.

The full local replay receipt is `/tmp/proteinlab-hybrid-v9-replay.json`. Restore the original distribution packet matching `f247c99246571d7061b941ca6969dc26da7c211c10eab7f0535b2467bbd8b70d`, provision its checksum-verified search input receipts through the existing cache CLI, then repeat a fresh submission and compare PDB bytes. The saved example and all historical run artifacts were preserved.

## Saved ubiquitin run

The 10.354-second saved run used the installed Hybrid v8 catalogue, 16 adaptive trajectories, the CPU and 2,048 evaluations. Both learned pair geometry and broad distance ranking defaulted off. The worker found no retained exact profile, and the exact ubiquitin geometry packet was absent from its E: index. The fallback attempted the independent reference path, whose 50-residue application and database cap excluded the 76-residue chain. The same-titled 48-residue history item was a different construct and had its own ESMFold result. [Original saved run](http://127.0.0.1:5174/workspace/414f2e7f-4dcd-477e-b7d2-a24af2342f2a)

The run used the installed empirical bank (SHA-256 prefix `884fa984`), the cached sequence-only PSIPRED profile (`b6ecf6da`) and query-only fragment ranking. The research continuation used the same fixed-valence scoring kernel with compact pivots, CUDA, eight adaptive trajectories and a different prepared bank (`92de7e64`). The exact conditioned UniRef A3M (`f818c273`) ranks donor placements, while the trRosetta packet (`f247c992`) supplies 152 sparse distance/orientation restraints, distribution-based initialization and up to 1,704 broad distance edges for candidate selection. The PSIPRED bytes match the app's cached input. Direct research runs requested no packing. The saved app run requested packing but reached the 64-residue packing limit.

Chromium loaded the saved selected backbone in Mol*. The analysis PDB, downloaded PDB and disk artifact had the same SHA-256, beginning `f59a5894`. All 76 residues were present. The export passed covalent and hard-clash checks, recovered none of the 73 experimental long-range Cα contacts and had a 31.33 Å Cα radius of gyration (11.49 Å for 1UBQ).

## Application behavior

- Hybrid v9 defaults to eight adaptive trajectories, learned pair distributions and broad-distance selection. A sequence-only submission resolves verified E: resources by the full query digest. The existing v8 catalogue and saved settings remain registered for replay.
- On a cache miss, an eligible retained exact-query alignment can run the pinned trRosetta SavedModel locally. The worker bounds the subprocess by the fold's remaining wall budget and caches a checked distribution-only output. Ordinary submission does not launch a new alignment search. Missing profiles, a failed or unavailable predictor and deliberately disabled guidance produce an explicit Classical fallback with a reason.
- The optional **Use prepared fragment fusion** setting replays a screened fused distance packet. That packet contains distances, weights, support and signed local volumes. Its fixed-valence bootstrap and continuation construct and select coordinates at execution time. An absent packet fails with `fragment_fusion_unavailable`. Width-20 fusion remains opt-in because transfer is mixed.
- The independent AI comparison queue accepts up to 128 residues. The widened sequence field and constraint preserve existing rows. The verified 76-residue run had an exact AFDB AlphaFold Monomer v2.0 reference. Explicit exact-coordinate anchor fitting remains a separate option. No AFDB, ESMFold or experimental coordinates entered the direct or fusion runs.
- The existing **Used inputs** and optimizer detail views show applied guidance, search-input digests, pair initialization, archive selection and fallback status. The saved metrics artifact also includes full preparation and selection provenance.

## Independent application measurement

The application worker saved each result before the independent assessor opened the experimental coordinates. TMscore computed GDT-TS, USalign computed reference-normalized TM-score, and a fixed correspondence gave the Cα RMSD. The physical audit reparsed the exported PDB and checked bond lengths, angles, peptide planes, chirality and hard steric clearance. The targets used their frozen experimental masks, comprising 76 ubiquitin, 35 villin and 98 acylphosphatase Cα sites. [Ubiquitin 1UBQ A1–76](https://www.rcsb.org/structure/1UBQ) · [Villin 1VII A42–76](https://www.rcsb.org/structure/1VII) · [Acylphosphatase 1APS](https://www.rcsb.org/structure/1APS)

| Application run | Evaluations | GDT-TS | TM-score | Cα RMSD (Å) | Worker runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original ubiquitin v8 Classical fallback (CPU) | 2,048 | 20.07 | 0.18698 | 29.17 | 10.354 s |
| Ubiquitin v9 sequence-only browser submission | 2,048 | 85.86 | 0.86640 | 1.29 | 9.227 s |
| Ubiquitin direct CUDA replay (3 seeds) | 512 each | 85.86 | 0.86640 | 1.29 | 3.621 s median |
| Ubiquitin width-20 fusion CUDA replay (3 seeds) | 512 each | 89.14 | 0.88461 | 1.42 | 4.172 s median |
| Villin direct CUDA replay (3 seeds) | 512 each | 73.57 | 0.45909 | 2.64 | 2.575 s median |
| Acylphosphatase direct CUDA control (1 seed) | 512 | 68.11 | 0.71492 | 3.58 | 5.371 s |

All 11 exports in the matched validation passed the fixed-valence and hard-clearance audit. The browser submission used an automatically assigned seed and matched the downloaded PDB and 76-residue Mol* model. Matching the research settings (CUDA, eight adaptive trajectories, 512 evaluations, 120 seconds, packing disabled, seeds 164297–164299 and one BLAS thread) reproduced all six selected ubiquitin PDBs byte for byte. Fusion raised GDT-TS and TM-score on this case while its all-Cα RMSD was higher. A repeat using the provisioned default E: paths scored 85.86 GDT-TS in 8.006 seconds at 2,048 evaluations and matched the original direct replay PDB byte for byte. A 36-residue villin variant exercised the cache-miss path from a retained alignment, produced and cached a new packet with 72 sparse pairs, and completed in 22.135 seconds. Trp-cage exercised both the no-eligible-homolog fallback and the missing-fusion error.

The worker timings include local preparation and artifact generation. Exact prepared replays exclude prior homology search, fragment-bank preparation and packet generation. The original and updated browser results ran on different devices and with different scientific inputs, so their runtimes are workload measurements. These are retrospective controls and do not establish general accuracy on new sequences. [Raw run and score receipts](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-app-guidance-verification-v2/assessment.json) · [Application viewer receipt](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-app-guidance-verification-v2/ubq-browser.json) · [Research configuration and assessment](PROTEINLAB_CASP_NEXT.md#ubiquitin-recovery-and-fixed-valence-follow-up)

## Local runtime setup

The default E: index is `/mnt/proteinlab-ssd/.local/casp-input-cache/pair-geometry-index.json`. The current scientific volume has exact entries for these three sequences. Other installations can provision inputs with the same generic CLI. Only trusted, screened scientific inputs belong in the index.

```sh
.venv/bin/python scripts/cache_casp_pair_geometry.py \
  --fasta "$query" --packet "$distributions" --receipt "$inference_receipt" \
  --alignment "$conditioned_a3m" --secondary "$psipred_ss2" --fragments "$fragment_bank"
```

Add `--fragment-metric "$fused_restraints"` for a screened fusion input, and install the `fragment-metric` extra for its fixed-valence bootstrap. A local trRosetta installation can use the default `.local/casp-models/trrosetta-v1/{savedmodel,packages}` paths under the scientific volume. `PROTEINLAB_CASP_PAIR_GEOMETRY_INDEX`, `PROTEINLAB_CASP_TRROSETTA_MODEL` and `PROTEINLAB_CASP_TRROSETTA_PACKAGES` override those paths. The model's `saved_model.pb` must match the installed digest. Use the existing [CUDA worker setup](CASP_CUDA.md) for the measured GPU configuration.

Validation ran against real Vite, FastAPI, PostgreSQL and worker processes in isolated schemas. The CUDA- and SciPy-enabled Python suite passed all 105 tests. The frontend production build passed with the existing Mol* chunk size warning. The original validation used an isolated preview. The integration above now serves v9 from the main checkout on port 5174 with a single Alembic head, preserving the separate example and 400-residue reference migrations.
