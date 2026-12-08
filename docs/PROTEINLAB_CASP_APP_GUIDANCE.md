# ProteinLab-CASP Hybrid application parity

## Automatic workspace Hybrid v11

Hybrid defaults to automatic preparation in catalogue migration 0026. An ordinary submission supplies the sequence and the standard Hybrid controls. The worker checks the verified read-only Drive inputs, then its separate writable exact-sequence cache. On a miss it accepts a validated retained alignment or searches the configured local sequence database with BLAST+. The worker projects one eligible hit per subject onto the submitted sequence, deduplicates projected homologs, and conditions the resulting A3M with the same trRosetta reader used by historical replays. The configured pinned trRosetta SavedModel produces only distance and orientation distributions. The worker checks the packet, the exact query, the model digest and the source alignment digest before it atomically publishes the successful cache entry. [BLAST+ tasks](https://www.ncbi.nlm.nih.gov/sites/books/NBK569839/) · [trRosetta method](https://pmc.ncbi.nlm.nih.gov/articles/PMC6983395/)

The existing fixed-valence search, score, archive selection, optional atomic refinement and final geometry gate determine the prediction. The default eight trajectories, 2,048 evaluations and 120-second wall budget carry over from v10. The existing 4–128-residue backbone and 64-residue atomic-refinement limits still apply. The alignment cascade shares up to 32% of the remaining budget, capped at 32 seconds. Inference uses at most one third of the remaining budget, capped at 30 seconds. Failed subprocesses and incomplete scratch are cleaned up. If valid learned guidance is unavailable, Hybrid uses its existing sequence-derived classical search and records the outcome and reason. AlphaFold DB and ESMFold continue through their independent comparison queue. V10 retains its historical failure behavior.

The restored Swiss-Prot archive contains 488,044 reviewed protein sequence records. Its SHA-256 is `e589e31dc83c44830dca8bb474fd7e6c1eae37b7494817012b2af5ccfef5f1f7`. Tests used NCBI BLAST+ 2.12.0, the original trRosetta model hash and TensorFlow CPU 2.21.0. The published model and archive parts are available in the Personal account's ProteinLab Scientific Backup folder. Managed startup can stage those assets in RAM from configured checksummed HTTPS sources. A failed optional restore leaves sequence-only classical folding available. [Swiss-Prot source](https://hpcwebapps.cit.nih.gov/refdb/dbview.php?id=29) · [Personal Drive folder](https://drive.google.com/drive/folders/16BwoUrGDvib-Zig1jIHAVdTK-vfKPiOi)

### Automatic evolutionary search across databases

On a cache miss, Hybrid starts with the configured local BLAST database. A larger local BLAST database can be configured with `PROTEINLAB_CASP_BLAST_FALLBACK_DATABASE` and `PROTEINLAB_CASP_BLAST_FALLBACK_RELEASE`. An optional final tier queries the UniRef-only ColabFold MSA API when `PROTEINLAB_CASP_COLABFOLD_URL` and `PROTEINLAB_CASP_COLABFOLD_AGENT` are configured. The managed development workspace enables this tier. Sequences reaching it are sent to the configured service. Use a local database for installations that keep sequence inputs local. The complete recovered 2013 NR archive is catalogued in Personal Drive. Its searchable BLAST prefix must already exist before the worker can use it. The application performs no database download or indexing during a fold. [Official ColabFold client](https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py) · [ColabFold usage guide](https://github.com/sokrypton/ColabFold/wiki)

Search stops once the alignment has eight representative rows including the query. Representatives are counted at 80% identity over at least 65% of query columns. This is an escalation heuristic. Remote alignments must match the exact query, pass the existing coverage and conditioning rules, and have at least four representative rows. A deeper tier only replaces an earlier verified alignment when it adds diversity. Timeouts and service errors leave earlier verified alignments available. When every source lacks eligible support, Hybrid reports classical fallback. The shared search window is capped at 32 seconds. Hosted lookup uses a single-query ticket, bounded polling and a size-limited response. It reads only the UniRef A3M member. A saved, unexpired ticket can resume after a timed-out fold. The public server does not disclose its current UniRef snapshot. An operator can set `PROTEINLAB_CASP_COLABFOLD_RELEASE` for a known hosted database revision.

The chosen alignment, source attempts, content digests and search configuration identity travel with the learned packet. The worker can reuse a verified local entry or restore it from a private Drive backup with the same search configuration. Failed deeper attempts keep shallow guidance usable for the current run and retryable for a later one. The bounded generated cache and existing optional writeback rules apply to all providers. Pinned exact-query guidance is checked before any search.

In an isolated workspace API replay of the public T0815-D1 sequence, local Swiss-Prot returned zero eligible homologs. The live hosted UniRef request supplied 2,975 conditioned rows in one submission and one archive download. trRosetta reproduced the established distribution packet and selected PDB byte for byte. The first fold took 27.75 seconds and the next execution used the cached guidance in 3.61 seconds. A separate replay through a local writable rclone mount uploaded the hosted-source alignment and packet. It then restored the bundle after the local generated cache was evicted, without another hosted request, and reproduced the same backbone.

On the managed workspace, the three guided CASP defaults at seed 164299 preserved all three PDB digests and averaged **84.13 GDT-TS**. For CLN025, both Swiss-Prot and live UniRef missed and the worker reported classical fallback. That run retained the previous seed 164297 score of **67.50 GDT-TS**. Mol* rendered the guided 106-residue T0815-D1 model and the 10-residue fallback with zero browser page errors. [Workspace, live search and mount-replay evidence, SHA-256 `981ae754010b71556d2b227fa7ef4a08e3ce18953a2eb7236a427a727aff2a14`](https://drive.google.com/file/d/1J6bBBrOzuUHV25cN898Ecp1CO-IAKer3/view)

### T0815-D1 guidance recovery and live replay, 2026-12-08

The resource recovery manifest had no verified copy of the original T0815-D1 alignment or guidance packet. One query to the public ColabFold MSA service used only the released 106-residue CASP domain and returned a UniRef alignment. The deployed UniRef snapshot was unavailable from the response. The existing trRosetta v1 model, pinned at `5c3a845b42e6aef5b36e84216c5433b8f0cd7a7cb4931db43f7df9934e121498`, ran with TensorFlow CPU 2.21.0, 2,975 accepted rows and 13.26 seconds of measured inference. It generated four distribution tensors and zero coordinates. The guide admitted 212 sparse pairs. The 4U13 experimental backbone entered only independent scoring after the selected models were saved. [Public CASP target classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5030193/) · [Official ColabFold client](https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py)

A six-run controlled workspace comparison used the same v11 build, three seeds, 512 evaluation cap, 120-second wall cap and CPU. The no-guidance arm scored **16.75 GDT-TS** for each seed. The new alignment and packet arm scored **84.20** for each seed, with Cα RMSD **2.17 Å** after fixed-mask superposition. Both arms passed backbone validation for all seeds. The three guided runs produced the same PDB SHA-256 `3320f6930589697015ee36c98f0b734d43ff390fcf2e13ae196e585254ccb2de`. The intervention was the complete sequence-only input bundle, so the measured difference combines the roles of the alignment and its derived distributions. [Matched API ablation](https://drive.google.com/file/d/1cj6hOZJzh2bTksgB32iZUOhs94PvwvRZ/view)

The new public benchmark inputs are available through the normal read-only guided-input catalogue. The managed worker downloaded the pinned runtime manifest, loaded the exact-sequence packet on an ordinary workspace submission, and rebuilt the final backbone. All nine live panel submissions passed backbone validation. Chromium rendered all 106 residues of saved [workspace run 82a666f1](http://127.0.0.1:5174/workspace/82a666f1-7b8c-4b5e-890b-cc877fcbf7a9) in Mol* with no page errors. The selected PDB matched the controlled guided arm byte for byte. [Live API receipts, browser evidence and independent scores](https://drive.google.com/file/d/1QviAKbHnQliDjAvUda2ETrnLXdXCV3hZ/view)

| Target | Historical v6 GDT-TS | Initial workspace v11 | Live v11 with recovered guide | Current guidance |
| --- | ---: | ---: | ---: | --- |
| T1152-D1 | 58.88 | 78.26 | 78.26 | Saved sequence-derived packet, 19 rows and 92 sparse pairs |
| T1006-D1 | 84.09 | 73.38 | 73.38 | Saved sequence-derived packet, 5 rows and 154 sparse pairs |
| T0815-D1 | 56.05 | 16.75 | 84.20 | Drive-backed regenerated packet, 2,975 rows and 212 sparse pairs |
| Mean | 66.34 | 56.13 | **78.61** | |

T0815-D1 had the demonstrable missing-guidance failure. The regenerated bundle reversed it without changing v11’s score parameters, search budgets or sampler. T1006-D1 retained active guidance and remained 10.71 points below the historical score. Its alignment depth and input provenance differ from the historical run, so a matched-input comparison is required to isolate the cause there. The historical v6 commit `2c301b5` used the same reduced objective family, trRosetta distribution format, eight search trajectories and fixed-valence pair initialization. It used offline exact-domain alignments, prepared secondary-state and fragment inputs, a CUDA scorer and consensus archive selection. V11 uses CPU here, includes a sparse CPU hydrogen-bond calculation with the same score parameters, retains the pair initializer, and enables broad inferred-distance archive ranking by default. The regenerated panel matches the published seeds, masks and evaluation ceilings. The absolute historical input and device match remains unverified. [Historical v6 methods and results](PROTEINLAB_CASP_PAIR_EMBEDDING.md#original-three-domain-retrospective-panel)

| Regenerated asset | SHA-256 | Personal Drive |
| --- | --- | --- |
| UniRef source archive | `6ebd66ee7f480ec28a980b09752334a7313b9243b5dc6ec3e06a3c026f71b9b3` | [source archive](https://drive.google.com/file/d/1tEFHDsqOk4ZfmwD77FWWeIk69AHjRTIp/view) |
| A3M | `3207d2a4bbcbb00947be787624fdd2c1eed1e30008651fd0ab154e20570c3660` | [alignment](https://drive.google.com/file/d/1EN1vBBUmZrSpTBVg4WF9sRD1O750loCE/view) |
| trRosetta distributions | `252f73346a89993a34cefba5c8a41d246052b09da73a48861c74544e8c505d20` | [guidance packet](https://drive.google.com/file/d/1GGqUZ1da5_XRCDRw2yzivG7zlhsuM_Wo/view) |
| Inference receipt | `b43d6c45f4b992cff71f4a4506c7ee311852c228da643ca6b2951ed60324b2e4` | [receipt](https://drive.google.com/file/d/1y1sZCg3hL6VIxAaYE3XJY29K7neQ1yUT/view) |
| Exact-query index | `e979b70a13b88348239dab5df2cea778fc5fa96aefa6ff27b56a15b0323eac78` | [guidance index v2](https://drive.google.com/file/d/1KwcCe_E8jybWVsoni3452x7ap6T57Ziv/view) |
| Runtime manifest | `be4eb22f44e317b41b9595689a386ebf66b2a5cf33d24754f5672948325c027a` | [runtime manifest v2](https://drive.google.com/file/d/1U2tEKwuOg5ybol5i5GvglysBKuSi1_Fg/view) |

With runtime manifest v2 configured, run the default historical protocol using `benchmark_workspace_hybrid.py` through the running API. This selects the three frozen targets and seeds and uses the installed v11 implementation. The managed workspace reads the same verified Miyazawa–Jernigan table digest in a separate checkout via `PROTEINLAB_MJ_DATA`. This keeps the score data available while independently checked branches share the runtime configuration.

### T1006-D1 deeper alignment and guidance refresh

T1006-D1 was the only target that still scored below the historical selected result after T0815-D1 recovered. A public sequence-only UniRef query through the same service yielded 3,600 eligible rows. The pinned trRosetta input cap admitted 3,072 rows, and the resulting packet supplied 154 sparse pairs. A matched six-run API comparison held the v11 implementation, CPU, seeds 164297–164299, 512 evaluations and 120-second ceiling fixed. The five-row Swiss-Prot input scored **73.38 GDT-TS** on all three seeds. The deeper alignment and its derived packet scored **89.94 GDT-TS** with Cα RMSD **1.39 Å** on all three seeds. All six exports passed backbone validation. The experiment measures the joint effect of the alignment and derived guidance. The experimental reference entered after the PDBs were sealed.

The running workspace uses the v3 manifest. The API records the configured manifest and BLAST release as a guidance resource revision in each automatic v11 result. An ordinary submission after updating the manifest requeued the stale T1006-D1 result at its existing seed. The next identical submission reused the refreshed result. The new PDB matches the isolated UniRef result, SHA-256 `6b0c5ff9482adc2dfa96f661ef37f06dedb50bb72ad15ca96ff3e1cc35fa6bbb`. On workspaces with one canonical result per sequence and algorithm, the benchmark runner requires explicit `--rerun-existing` before it can replace an existing result. It captures each run’s PDB and metrics before submitting the next seed.

All nine live API reruns at the historical 512-evaluation ceiling passed the backbone validator. T1152-D1, T1006-D1 and T0815-D1 scored **78.26**, **89.94** and **84.20** GDT-TS at each seed, for a mean of **84.13**. The browser rendered all 46, 77 and 106 residues in Mol* with zero page errors. The evidence archive includes the matched-input ablation, run receipts, exported coordinates, browser checks and the separate scoring protocol. For T0815-D1 that protocol uses a freshly mapped 4U13 model with the same 106-site mask, SHA-256 `0f261518baf281ff001df0bc618591c4ed8ceddacc696c7d810cee719b1f73f9`. The regenerated file’s digest differs from the historical prepared PDB. The current CPU backend, newer UniRef alignments and v11 selection rule also differ from the historical replay. [Workspace and ablation evidence, SHA-256 `8fada5ff58780ccadd3800d25a090fda52b358c272362f7537b2b8fbdb9538ac`](https://drive.google.com/file/d/1ebwyIGCAqWD_qOqLg6C1zQ40AoCVKFL3/view)

After changing the managed Drive URL and pin, restart the managed mount, API and worker once active folds have finished. The restarted worker and API must use the same manifest pin. The mount verifies the index and reads payload blocks with a 16 MiB cache.

The ordinary workspace budget of 2,048 evaluations yielded the same three scores and byte-identical PDBs at seed 164299. The API reported 3.16, 4.67 and 8.36 seconds for T1152-D1, T1006-D1 and T0815-D1 respectively. [Default-budget run evidence, SHA-256 `17fa021558045b0ab12ab7adb2162199aad280721c519c100ba47c415dd2698a`](https://drive.google.com/file/d/1bW1TIY11mDZDrEhhfBI4b3vWFoYJFMr9/view)

If the pinned index is unreadable or rejects a packet, Hybrid can still complete with local guidance or classical fallback. The result is retryable because the recovered index can provide better inputs at the same pin. An index that loads and has no matching record is a stable miss. An isolated workspace API and worker replayed T0815-D1 with real Swiss-Prot and the v3 pin fixed. During the missing-index run, Swiss-Prot found no eligible homologs and the worker delivered a valid classical backbone. Restoring the Drive index caused the same request to requeue and reproduce the verified guided PDB byte for byte. The following submission reused it. [Outage replay and exports, SHA-256 `fd7518ad47d97ced26b4b42901d25726c9688c317c79d896817131d8c145a1f7`](https://drive.google.com/file/d/1vWFRbCvCqqUT9Tk_H7AMWBYG3AnwnOMr/view)

| T1006-D1 asset | SHA-256 | Personal Drive |
| --- | --- | --- |
| UniRef source archive | `f87d84e19a00b300cdffae6182fecf661d45fa1acba818f4f51f35edce7af82d` | [Source archive](https://drive.google.com/file/d/1s-nDFa9-MDfuBiEeK0WKDYFywBU5GjyH/view) |
| A3M | `85620638cf99266bcc9bf2e239c629082dd8ff3642517825f2ed156f1a3e8d5d` | [Alignment](https://drive.google.com/file/d/1FRiCVLDIJE-xFUUD4h_gYhVmkfdyU3DQ/view) |
| trRosetta distributions | `e95bf9cd4f384b50f97b35d16733455e64f4f30c55c677e9ba583876f92ebf53` | [Guidance packet](https://drive.google.com/file/d/19xQ6YHUyld6YBCZklJ5Ph3BtU5KB-D4r/view) |
| Inference receipt | `2694c8b7436f9eb3b11c3a502072b275dbf1404c4f5274390f2f820374234908` | [Receipt](https://drive.google.com/file/d/1PU-pJViTMuJt1uBkMclgjTeMzcYIiqpX/view) |
| Exact-query index | `a45c62559db0f5f4446d1d0b51333bd0ba60b9d1d83fafb892c3e08098fe7e18` | [Guidance index v3](https://drive.google.com/file/d/1bK3Sn2M0a2D1Dfq6PiStF36GV41cWrvH/view) |
| Runtime manifest | `f4f7ea9f0947fa770994556de69598c43993ce0fef903cf8616275362d62a202` | [Runtime manifest v3](https://drive.google.com/file/d/1WnB0Nv91qIobzuMwHdylaqQj0Dfpzwpx/view) |

### Additional cache-miss controls

Two public structures absent from the Hybrid input cache were submitted through the live API with the default 2,048-evaluation budget and seed 164297. The constructs used the observed chain A sequences of 1ENH and Top7 1QYS (author residues 3–94, with MSE represented as methionine). Each warm run rebuilt the same PDB bytes as its cold run. Both controls passed backbone validation. Top7 had insufficient sequence support and remained Classical fallback. Its low GDT-TS quantifies the accuracy limit of that fallback on this construct. [1ENH](https://www.rcsb.org/structure/1ENH) · [1QYS](https://www.rcsb.org/structure/1QYS) · [Sealed runs and reference mappings, SHA-256 `f67586ff5f2e495483f6a8b3a8b856129da496727eeae5a557b0cb28031e8396`](https://drive.google.com/file/d/1ppAv_MbfGKz_HjbCjRsQJDr9PMPIF7rT/view)

| Target | Residues | Cold → warm guidance | Cold / warm seconds | Cold / warm peak MiB RSS | GDT-TS | Cα RMSD Å |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1ENH | 54 | Generated → cached | 22.37 / 3.46 | 2,283 / 122 | 90.28 | 1.45 |
| 1QYS | 92 | Classical → Classical | 7.17 / 5.96 | 329 / 336 | 23.10 | 18.09 |

A separate guided control used the 108-residue reduced thioredoxin sequence from 1XOB. The query was absent from the pinned catalogue and the generated guidance cache before submission. At the standard budget and seed 164297, local BLAST produced 275 alignment rows and local trRosetta supplied 216 sparse pairs. The cold run took 31.47 seconds and peaked at 2,349 MiB sampled worker-tree RSS. The warm run reused the guidance and took 8.14 seconds at 129 MiB. Both returned byte-identical, validated backbones. Mol* displayed all 108 residues. Agreement with the first experimental NMR model was **41.90 GDT-TS** and **10.87 Å Cα RMSD**. This separate control measures the memory cost of generating guidance and a case where guided folding still missed the experimental topology. The 128-residue backbone limit stays in force. [1XOB](https://www.rcsb.org/structure/1XOB) · [Workspace evidence and portable generated guidance, SHA-256 `5cf12ec2f29684fc23390643f6ce58843316995bcd06fb9493efa9a412c35ae2`](https://drive.google.com/file/d/18Agvr2OpwU4cXvFtdfgUhsI-hMs7tpvT/view)

### Workspace sequence-length boundary

Three additional public monomer sequences were submitted through the managed Hybrid v11 code in an isolated workspace with a fresh generated cache and private Drive destination. Each ran at the 2,048-evaluation, 120-second defaults. The 128-residue sequence was submitted with the regular Fold button. Its warm replay used the seed assigned by that submission. Mol* displayed all 128 residues without page errors. A separate 129-residue request received HTTP 422 with `solver_limit_exceeded`.

| Target | Observed Cα sites | Cold / warm time (s) | Cold / warm peak worker-tree RSS (MiB) | Learned sparse pairs | GDT-TS | Cα RMSD (Å) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S6 · 1RIS | 97 | 38.10 / 6.26 | 2,285 / 134 | 194 | 64.95 | 3.22 |
| Angiogenin · 1AGI | 125 | 41.64 / 8.84 | 2,388 / 136 | 250 | 22.60 | 15.01 |
| Dead ringer domain · 1C20 | 128 | 43.65 / 9.96 | 2,289 / 136 | 256 | 32.42 | 11.30 |

Cold runs generated local trRosetta guidance and published the bundles. A direct Google Drive readback verified all three alignment and distribution hashes. Every warm run reused its cached guidance and reproduced its cold PDB byte for byte. The scores use full observed chain A correspondence with one seed per target and are separate from the three-domain guided mean. Angiogenin has three deposited disulfides, and the solver received the sequence alone. The independent ESMFold comparison queue logged one HTTP 504. The isolated worker exceeded the harness shutdown grace period after all folding results, browser evidence and independent scores were sealed. It subsequently exited. The private archive `Verification/proteinlab-v11-length-panel.tar.gz` has SHA-256 `a0ddc230eea97f595b57307db97dd412d2771235aca73958897c77bf42df6ca2`. [1RIS](https://www.rcsb.org/structure/1RIS) · [1AGI](https://www.rcsb.org/structure/1AGI) · [1C20](https://www.rcsb.org/structure/1C20)

The managed worker now runs blocking independent reference retrieval in a cancellable subprocess. On shutdown a pending reference stays queued for the next worker. In a controlled test against a stalled loopback HTTP provider, the previous synchronous reference call held worker shutdown beyond two seconds. With the fix, the worker exited about **0.21 seconds** after SIGTERM, and a restarted worker completed the same PostgreSQL queue row and saved the expected artifact bytes. The workspace and private Drive services returned to ready after deployment. The private receipt `Verification/proteinlab-reference-worker-shutdown-verification.tar.gz` has SHA-256 `84e67430faae52c010f8ec00d07772ccdabd61a61dcb7c52d133111edd670e79`.

### Guided accuracy, search budget and alignment depth

The experimental and exported backbones were evaluated using the same virtual Cβ coordinates and the stock broad-distance ranking residual. A separate replay held the learned packet, alignments, secondary-structure inputs and seed fixed while changing the cap from 2,048 to 8,192. All five baseline PDBs reproduced their saved workspace digests. Coordinates were opened for scoring after the replay exports were sealed. [trRosetta distance and orientation distributions](https://pmc.ncbi.nlm.nih.gov/articles/PMC6983395/)

| Target | Broad RMS distance residual, experimental / saved (Å) | Selected GDT-TS, 2,048 → 8,192 | Best retained GDT-TS at 8,192 |
| --- | ---: | ---: | ---: |
| S6 · 1RIS | 1.10 / 1.69 | 64.95 → 64.43 | 67.78 |
| Angiogenin · 1AGI | 3.33 / 6.85 | 22.60 → 23.20 | 25.00 |
| Dead ringer · 1C20 | 2.36 / 3.61 | 32.42 → 35.35 | 36.91 |
| Thioredoxin · 1XOB | 1.03 / 4.43 | 41.90 → 42.82 | 53.01 |
| T0815-D1 | 0.97 / 1.03 | 84.20 → 82.55 | 84.20 |

For 1XOB, all 123 learned sparse pairs separated by at least 24 residues fell within 12 Å in the experimental structure. The saved fold satisfied 72.4% at that threshold. In 1C20, the larger-budget fold reached 2.14 Å broad residual while scoring only 35.35 GDT-TS. Distance fit alone remains insufficient to select or certify native topology.

A separate 1C20 probe submitted the public sequence to the configured UniRef service. The conditioned alignment grew from **25** to **3,044** rows. Both alignments reached the cascade's capped count of eight diverse representatives. With the same standard budget and seed, the hosted alignment raised GDT-TS from **32.42 to 45.90** and reduced Cα RMSD from **11.30 to 10.17 Å**. An isolated workspace worker loaded the verified hosted packet from its cache and reproduced the improved PDB byte for byte. Mol* rendered all 128 residues. This initial experiment used one target and one seed. The data and receipts are in private Drive at `Verification/proteinlab-guided-attribution-and-depth.tar.gz`, SHA-256 `4fbd1beab084bc28e56614131e27aadb5a0e5388b146104a4283581932b79ed9`.

#### Deeper UniRef on four guided controls

The follow-up replay held the trRosetta model, secondary-structure inputs, folding code and 2,048-evaluation budget fixed. It replaced each local Swiss-Prot alignment and its derived guidance together, then scored two paired seeds against the full observed experimental Cα chains. All 16 predictions passed backbone validation. Each archived baseline PDB reproduced byte for byte. The extended provider probes used up to 65 seconds each, and the scores below are from sealed solver replays. [ColabFold homology search method](https://pmc.ncbi.nlm.nih.gov/articles/PMC9184281/)

| Target | Swiss-Prot / UniRef rows | Swiss-Prot mean GDT-TS | UniRef mean GDT-TS | Hosted search |
| --- | ---: | ---: | ---: | ---: |
| Angiogenin · 1AGI | 135 / 2,073 | 22.80 | 38.80 | 22.95 s |
| Ribosomal S6 · 1RIS | 303 / 3,072 | 64.95 | 36.34 | 19.18 s |
| Thioredoxin · 1XOB | 275 / 3,072 | 42.02 | 22.92 | 63.66 s |
| Dead ringer · 1C20, development repeat | 25 / 3,044 | 32.81 | 45.02 | 30.59 s |

Across the three transfer controls, mean GDT-TS fell from **43.26 to 32.69**. The predeclared deployment gate required at least a three-point mean gain, no target loss greater than five points, valid backbone geometry and fit within the ordinary search deadline. The current routing remains in place.

In a post hoc check, the two packets for each of 1AGI, 1RIS and 1XOB were equally precise on their own top L/2 long-range predicted Cβ contacts, using a 12 Å threshold and sequence separation of at least 24 residues. The hosted packet also had a lower mean squared contact-probability error across all long-range pairs on all four targets. The folds for 1RIS and 1XOB still degraded at the same downstream budget. This leaves sampling, ranking and the use of the full distance and orientation distributions open as explanations for the decline.

The alignments, packets, selected PDBs, experimental inputs, scripts and scores were backed up to private Drive at `Verification/proteinlab-uniref-depth-transfer.tar.gz`. A direct authenticated download reproduced SHA-256 `0697d2121662a7c4e98f3f831d3e81a030a77d816c98d784174c2e681af5b969`.

### Cold guidance memory audit

The pinned CPU TensorFlow runtime ran two cold subprocesses per condition on three verified alignments, from 106 to 128 residues. The largest RSS increase occurred between loading the SavedModel and returning its output tensors. Stock peak process RSS ranged from **2,219 to 2,275 MiB**, with median wall times of **19.63–22.52 s** across the three targets. The separate worker and filesystem caching costs are outside these measurements. [TensorFlow CPU profiling](https://www.tensorflow.org/guide/profiler)

With two glibc allocation arenas and a fixed 128 KiB mmap threshold, all six distribution packets matched the pinned digests. Peak RSS fell **10–12%**, while median wall time rose **17–19%**, exceeding the frozen 10% regression threshold. Trimming the heap once after loading had little effect on the later RSS peak. Disabling TensorFlow's graph optimizer reduced RSS by roughly **25–27%** and sped up these runs. It changed all six packet digests and swapped the order of two selected T0815-D1 pairs, despite preserving the selected pair set and all maximum-probability bins in this panel. The production inference configuration stays in place. The repeat runs, process checkpoints and receipts are in private Drive at `Verification/proteinlab-cold-inference-memory-audit.tar.gz`, SHA-256 `bb8d7d065dd406fbdee0a8c7997ee2e82c6b2731a87c8a18c8aa5422c3624275`. [glibc allocator tunables](https://www.sourceware.org/glibc/manual/latest/html_node/Memory-Allocation-Tunables.html)

### Short-hairpin classical fallback audit

The workspace ran Chignolin and CLN025 at the default 2,048-evaluation, 120-second budget for seeds 164297–164299. Swiss-Prot returned no eligible alignment, PSIPRED assigned coil throughout both sequences, and the optional fragment library was absent. An additional Trpzip2 run used the same settings and scored against the 12 standard residues of NMR model 1. The experiment excludes its noncanonical amide cap from the residue mask. Experimental coordinates were opened after export. [Chignolin 1UAO](https://www.rcsb.org/structure/1UAO) · [CLN025 2RVD](https://www.rcsb.org/structure/2RVD) · [Trpzip2 1LE1](https://www.rcsb.org/structure/1LE1)

| Classical fallback | Mean GDT-TS | Mean Cα RMSD (Å) | GDT-TS, individual seeds |
| --- | ---: | ---: | --- |
| Chignolin `GYDPETGTWG` | 69.17 | 3.70 | 57.50, 75.00, 75.00 |
| CLN025 `YYDPETGTWY` | 71.67 | 3.35 | 67.50, 77.50, 70.00 |
| Trpzip2 `SWTWENGKWTWK` | 55.56 | 5.34 | 54.17, 56.25, 56.25 |

Six independent reruns reproduced the workspace PDBs byte for byte while retaining the candidate archives. The six selected Chignolin and CLN025 backbones were 2.86–3.73 Å from their references. Only one archive contained a model within 2 Å. In that Chignolin run, consensus selected a 3.72 Å model over a 1.92 Å candidate with a worse reduced objective. The minimum-energy candidate was farther from the native structure than the selected candidate in four of six runs. Several minimum-energy candidates carried consecutive `i+4` hydrogen bonds typical of helices. In a scoring-only diagnostic, projecting the experimental torsions into the solver’s fixed geometry gave 0.42 Å and 0.25 Å Cα RMSD for Chignolin and CLN025. Each projected backbone scored worse than the three selected predictions for its sequence. Taken together, the tests show insufficient sampling of native-like candidates and a reduced score that can prefer incorrect topology.

Three fixed-budget sampling pilots tested adjacent torsion-prior changes and ideal type I, I′, II and II′ β-turn proposals. None improved the selected mean RMSD of both peptides. A separate matched donor pilot used the existing homolog screen and fragment ranking. The v1 library scored 70.00 and 68.33 GDT-TS for Chignolin and CLN025, and the v2 reconstruction scored 68.33 on both. Neither library improved both targets on GDT-TS and RMSD. These pilots stayed out of the workspace solver. [Ideal β-turn classes](https://pubmed.ncbi.nlm.nih.gov/7756980/)

All eight donor PDBs matched the published project manifests. The original 996-window v1 artifact reproduced byte for byte. The v2 reconstruction extends it to 2,447 windows. Its artifact digest differs from the original v2 hash, so it carries its own identity. Both libraries are available in Personal Drive for repeat experiments. [Exact v1, SHA-256 `cceb85f633274bde8979112e53166377ab5e3efab0113f2fbb5acfae03c3f846`](https://drive.google.com/file/d/1U5qd0T476k4_Pg5I35KzZNP18-Q15Zuz/view) · [v2 reconstruction, SHA-256 `d632d3256944301a8a6cf86a919b1093b90f8916452a0bfb79c2c370fd7180c7`](https://drive.google.com/file/d/1fhZBbLCZ6pa44-pBg5tUdfqqD-UpN7At/view)

The actual Fold button also created fresh runs for both ten-residue peptides against isolated PostgreSQL, the normal API and worker, and the running workspace. Mol* rendered all ten residues with zero page errors, and the PDB downloads matched the API digests. Their newly assigned seeds gave 67.50 GDT-TS each and 4.94 Å and 3.87 Å Cα RMSD. [Frozen benchmark protocol](../scripts/hybrid_short_hairpin_panel_v1.json) · [Audit, candidate archives, pilots and browser evidence, SHA-256 `9dca1eb7d6861d63711e35db6aff8fec299584f7bbd8e716515550ba6996b82c`](https://drive.google.com/file/d/18AINvdpL0UjlyhJHA84BJJ7-dzPdjpup/view)

As a single-sequence diagnostic, the saved independent ESMFold v1 predictions scored **95.00** and **90.00** GDT-TS against Chignolin and CLN025, at **0.99 Å** and **1.36 Å** Cα RMSD. A separate matched solver pilot converted each prediction into the seven eligible Cα distance restraints under the existing confidence and separation rules. The pilot used those distances without coordinate initialization. Across the same three seeds, Hybrid reached **70.00** and **69.17** GDT-TS, versus **69.17** and **71.67** for the stock classical search. The seven-distance formulation did not transfer the independent predictions’ accuracy to both Hybrid folds. The outputs were sealed before comparison with the experimental structures. [ESMFold method](https://www.science.org/doi/10.1126/science.ade2574) · [Single-sequence pilot and sealed exports, SHA-256 `8fa3a0de4619e937df77b71b4ccaf20ee8685f7f49dc55bb8f414ec1986b7d57`](https://drive.google.com/file/d/1Tm6BmgcAJiuKt8-cTCgoi5Bg5CSwBcdo/view)

### Classical fallback evaluation budget

An offline audit compared the 2,048-evaluation default with an 8,192-evaluation cap using the same three seeds, eight CPU trajectories, 120-second wall limit and local secondary-structure inputs. The test excluded alignments, templates, fragments and learned guidance. It covered both development hairpins and five experimental controls, including the 37-residue 1E0L WW domain. The 12 baseline PDBs for Chignolin, CLN025, Trpzip2 and Top7 reproduced the prior offline outputs byte for byte. All 42 selected and 1,008 archived backbones passed geometry validation and were sealed before independent experimental scoring. [Trp-cage](https://www.rcsb.org/structure/1L2Y) · [Villin headpiece](https://www.rcsb.org/structure/1VII) · [1E0L WW domain](https://www.rcsb.org/structure/1E0L)

| Target | Selected mean GDT-TS, 2,048 → 8,192 | Best retained mean GDT-TS, 2,048 → 8,192 | Selected mean Cα RMSD Å, 2,048 → 8,192 |
| --- | ---: | ---: | ---: |
| Chignolin | 69.17 → 69.17 | 79.17 → 81.67 | 3.70 → 4.13 |
| CLN025 | 71.67 → 67.50 | 80.83 → 79.17 | 3.35 → 3.64 |
| Trpzip2 | 55.56 → 53.47 | 62.50 → 65.28 | 5.34 → 5.45 |
| Trp-cage | 64.58 → 65.42 | 70.83 → 72.08 | 4.24 → 4.19 |
| Villin headpiece | 42.36 → 44.45 | 55.79 → 48.61 | 6.96 → 7.37 |
| 1E0L WW domain | 28.83 → 29.05 | 32.21 → 36.71 | 8.92 → 8.93 |
| Top7 | 23.28 → 24.27 | 25.09 → 25.72 | 17.11 → 12.73 |

The larger cap used four times as many coarse scores and failed the preregistered gate of at least five GDT-TS points and lower RMSD on both development hairpins. On Chignolin and Trpzip2, the best retained GDT-TS rose while selected GDT-TS stayed flat or fell. Model selection therefore left some gains in the retained archive. The low achievable Top7 and WW domain scores at either cap also point to limited conformation coverage. The runner, frozen protocol, inputs and sealed results are in private Drive at `Verification/proteinlab-classical-budget-audit.tar.gz`, SHA-256 `6868a3037472a181c39215c2e3c93750c8fdfba7fc8ef5349a593efd5358070d`.

### Classical fallback ranking audit

Six selection rules chose from the same 42 retained candidate pools without running additional folding evaluations. The rules were stock consensus, minimum reduced energy, two existing Cα sheet bonuses with weights 1 and 3, and joint energy/geometry ranks using either Cα sheet geometry or registered backbone hydrogen-bond ladders. Choices were sealed before reading experimental labels. Replaying with only the candidate PDBs, protocol and energy ledger reproduced every decision byte for byte. [Cα sheet geometry](https://doi.org/10.1186/1472-6807-5-17) · [Hydrogen-bond bridge patterns](https://doi.org/10.1002/bip.360221211)

At the default budget, minimum-energy selection scored **70.00 / 67.50 / 43.75** GDT-TS on Chignolin, CLN025 and Trpzip2. Both weighted sheet bonuses chose those same models. The joint Cα geometry rank scored **67.50 / 66.67 / 46.53**, against stock consensus at **69.17 / 71.67 / 55.56**. No tested rule passed the frozen gate. The existing low-energy-half screen excluded every best-GDT candidate in **10 of 21** default-budget runs, including two Chignolin seeds. In the three CLN025 default-budget runs, a best-GDT candidate survived the screen each time, with **80.83** mean archive-best GDT-TS.

The hydrogen-bond observer found no adjacent registered bridges in the 1,007 unique within-run archive candidates. The same observer detected such links in the deposited Chignolin, Trpzip2, WW domain and Top7 controls. CLN025's reference also returned zero under this definition. Those results identify a missing structural feature in the retained pools and limit what a ladder-based selector can recover. The audit stayed offline. The sealed choices, methods and metrics are in private Drive at `Verification/proteinlab-classical-archive-ranking.tar.gz`, SHA-256 `79f1c57707281d64849c0f5d7a119a344e7100c6be4356a2ecc09a9ff755af8a`.

The follow-up replay applied the existing trajectory-balanced consensus and energy ranks to the full retained pool. All 42 original selections, 1,008 archive PDB digests and evaluation counts reproduced exactly. Ranking decisions were sealed from the replayed trajectories before experimental labels were joined. At 2,048 evaluations, full-pool consensus changed 12 of 21 choices. Chignolin reached **74.17** GDT-TS from **69.17** with Cα RMSD effectively flat at **3.70 Å**. CLN025 stayed at **71.67**, Trpzip2 fell from **55.56** to **52.08**, and villin rose from **42.36** to **48.15**. Every full-pool winner at either budget still came from the original low-energy half. The added candidates changed the votes for existing contenders. This policy failed the frozen two-hairpin gain and RMSD gate. Evidence is in private Drive at `Verification/proteinlab-full-archive-consensus.tar.gz`, SHA-256 `bc3f89e41ab5c7c3acc62b122d4fa6d8dc4268f7b4339aa137688af5c60d044f`.

### Whole-hairpin sampling pilot

Two offline arms tested the existing whole-hairpin torsion reflection on the seven-target panel at the standard 2,048-evaluation cap. The first put the motif in one of the eight starts. The second also used it in half of eligible splice calls. Both used a random sequence-eligible window with two to four residues per strand arm and a two-residue type II′ turn. The stock score and selector were used in both arms, and all 42 runs matched the corresponding control's coarse evaluation count. All 1,050 exported backbones passed geometry validation. The new PDBs were sealed before scoring against the frozen experimental masks. [Short β-hairpin families](https://www.nature.com/articles/316170a0) · [Observed turn preferences](https://pmc.ncbi.nlm.nih.gov/articles/PMC2142776/)

| Target | Selected mean GDT-TS, stock / motif start / start and blocks | Best retained mean GDT-TS, stock / motif start / start and blocks |
| --- | ---: | ---: |
| Chignolin | 69.17 / 70.00 / 68.33 | 79.17 / 84.17 / 76.67 |
| CLN025 | 71.67 / 68.33 / 67.50 | 80.83 / 77.50 / 76.67 |
| Trpzip2 | 55.56 / 47.22 / 50.69 | 62.50 / 61.81 / 73.61 |
| Trp-cage | 64.58 / 61.67 / 64.58 | 70.83 / 71.67 / 69.58 |
| Villin headpiece | 42.36 / 47.45 / 49.30 | 55.79 / 55.09 / 55.55 |
| 1E0L WW domain | 28.83 / 31.08 / 26.57 | 32.21 / 34.01 / 34.46 |
| Top7 | 23.28 / 24.28 / 23.91 | 25.09 / 25.82 / 26.08 |

The startup geometry check covered all 478 eligible windows and reproduced the existing scalar torsion transform. Of these, 465 received a finite stock score and 299 had a registered backbone hydrogen-bond ladder. Only five unique models with registered ladders survived in the final pilot archives, one for the WW domain and four for Top7. Candidate construction could therefore produce the local geometry, while the search and archive seldom retained it. Neither arm passed the frozen accuracy gate on Chignolin and CLN025. The runner, checks and sealed outputs are in private Drive at `Verification/proteinlab-whole-hairpin-sampling.tar.gz`, SHA-256 `eee0887da729713b47d93d377b723ddb285662fa40b09086d3e64ea079b44455`.

An instrumented replay of the 21 start-and-block runs reproduced all 525 selected and retained PDB hashes. It observed **1,015** scoring events with a registered ladder across **38,400** charged coarse calls. Of those, **533** received a nonfinite stock score, **170** received a finite score but did not enter the archive, **307** entered and were replaced or evicted, and **five** remained. These counts are per scoring event. Chignolin and CLN025 together produced nine finite-score ladder events across six runs, four reached the archive, and all four were removed before selection.

A diagnostic reserve kept the lowest-stock-energy valid ladder from each of the 18 runs with one available. The reserve was sealed before experimental scoring. It tied the best retained GDT-TS in two runs and fell below it in 16. This result rules out an accuracy gain from the tested single-slot rule on these pools. The trace and reserved PDBs are in private Drive at `Verification/proteinlab-ladder-survival-audit.tar.gz`, SHA-256 `c865ed79d152b8e37cb12b057b6e214430fe893b1d2e072e34a8b5d807f2dd3e`.

### Single-sequence backbone fitting pilot

A retrospective pilot used archived exact-sequence ESMFold v1 predictions as explicit backbone inputs. ProteinLab rebuilt its own covalent backbone and fitted the confidence-selected Cα positions. The three CPU seeds per target shared a 2,048-evaluation cap. Experimental coordinates were opened for scoring after sealing the valid PDBs. The table reports means over those seeds.

| Target | Experimental reference | Classical GDT-TS | Masked torsion seed GDT-TS | Continuous torsion seed GDT-TS | Continuous seed Cα RMSD Å |
| --- | --- | ---: | ---: | ---: | ---: |
| Chignolin | 1UAO | 69.17 | 92.50 | 92.50 | 0.99 |
| CLN025 | 2RVD | 71.67 | 90.00 | 90.00 | 1.34 |
| Trpzip2 | 1LE1 | 55.56 | 97.92 | 97.92 | 0.55 |
| 1FSD | 1FSD | 53.27 | 78.57 | 78.57 | 3.01 |
| Top7 | 1QYS | 23.28 | 23.19 | 96.20 | 0.77 |

Top7 excluded two internal sites from its confidence mask. Taking initial torsions only from consecutive masked positions disrupted the starting fold, and the fit returned to classical search. Seeding torsions across the continuous span between the first and last selected positions recovered the fit while preserving the original Cα objective and steric checks. All 12 runs on the four targets with continuous masks reproduced the original masked-fit PDBs byte for byte. Top7 was the only interior-gap case in this retrospective panel. These measurements describe offline explicit fitting and are separate from the automatic Hybrid v11 benchmark. The protocols, runner scripts, sealed artifacts and accuracy reports are in the private `Verification/proteinlab-single-sequence-anchor-audit.tar.gz` archive with SHA-256 `6a973f8ecad5cf5e2b23c514dd2d0726b0d83e4ea9e78f1837bd7a4293cf3b7d`.

### Workspace measurements

Every cell below was newly submitted to `POST /v1/runs` with the standard Hybrid defaults and seed 164297. All ten completed with a valid backbone. Search and inference occurred during five submissions. Ubiquitin used a verified Drive packet. Classical folding handled four submissions. Experimental scoring used the downloaded workspace PDB after the prediction was sealed. Values show worker execution time, sampled peak CPU RSS summed across the worker process tree, and the selected reduced objective. The guided and classical objectives include different terms and lack a shared physical-energy scale.

| Target | Residues | Guidance | Seconds | Peak MiB RSS | Objective | GDT-TS | Cα RMSD Å | Cα lDDT |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CLN025 `YYDPETGTWY` | 10 | Classical | 2.35 | 283 | −37.63 | 67.50 | 3.50 | 0.589 |
| Trp-cage 1L2Y | 20 | Generated | 26.26 | 2213 | −231.66 | 58.75 | 5.82 | 0.597 |
| FSD-1 1FSD | 28 | Classical | 4.72 | 290 | −168.80 | 49.11 | 7.74 | 0.445 |
| Villin 1VII | 36 | Generated | 34.76 | 2236 | −2384.69 | 68.75 | 3.30 | 0.607 |
| Pin1 WW 1E0L | 37 | Generated | 29.93 | 2268 | −2360.43 | 79.05 | 2.78 | 0.695 |
| Ubiquitin 1UBQ | 76 | Drive packet | 17.91 | 113 | −5284.09 | 85.86 | 1.29 | 0.843 |
| Unseen peptide | 19 | Classical | 3.70 | 308 | −101.56 |  |  |  |
| T1152-D1 | 46 | Generated | 30.52 | 2253 | −2910.10 | 78.26 | 1.80 | 0.756 |
| T1006-D1 | 77 | Generated | 34.73 | 2305 | −5241.31 | 73.38 | 2.77 | 0.707 |
| T0815-D1 | 106 | Classical | 12.12 | 322 | −816.18 | 17.22 | 17.69 | 0.234 |

The exact CLN025 query also completed in 2.00 seconds when the configured database was unavailable. With the restored database it found no eligible homologs. Its 3.50 Å Cα RMSD uses model 1 of the 2RVD NMR ensemble. The unseen peptide has no experimental reference in this panel. Chromium rendered both the classical CLN025 and the learned-guided villin structures in Mol* with zero page errors. Ubiquitin reproduced the prior selected PDB bytes at SHA-256 `6a55cadfd7a840523cf11aacd1f9c06da3eb2bb23ce168b13ad5f6b7fcbc9b41`. [CLN025 experimental structure](https://www.rcsb.org/structure/2RVD)

### Historical CASP replay

Nine additional workspace runs used the three original seeds and the original 512-evaluation and 120-second caps. All nine passed backbone validation. T1152-D1 and T1006-D1 reused the distributions generated in the first workspace panel and each retained fresh prediction artifacts. T0815-D1 again used classical folding. The earlier v6 study used offline, deeper, exact-domain inputs with prepared fragments and secondary-state files and a different archive selection policy. Its best-retained column also selected structures retrospectively during scoring. The three-seed workflow comparison below controls sequence, residue mask, seed and budget while exposing the effects of the different preparation and selection policies. [Original v6 study](PROTEINLAB_CASP_PAIR_EMBEDDING.md#original-three-domain-retrospective-panel)

| Target | v6 selected GDT-TS | v11 selected GDT-TS | v11 elapsed, seconds | v11 guidance |
| --- | ---: | ---: | ---: | --- |
| T1152-D1 | 58.88 | 78.26 | 1.71–1.82 | Warm generated cache |
| T1006-D1 | 84.09 | 73.38 | 2.93–3.04 | Warm generated cache |
| T0815-D1 | 56.05 | 16.75 | 4.45–4.63 | Classical |
| Mean | 66.34 | 56.13 | | |

The largest discrepancy is T0815-D1. The restored Swiss-Prot snapshot supplied no eligible MSA, so the production run lacked the constraints that drove the historical result. The old exact packet is absent from the active Drive index. The pinned model and the 512-evaluation limit on their own cannot reproduce the historical benchmark. The score loss on guided T1006-D1 is measured with current automatic inputs and selection. These data do not isolate the effects of each. Modern search inputs and retrospectively scored domains also prevent treating the results as blind CASP submissions.

To reproduce, configure the managed runtime using the asset links below, run `.venv/bin/alembic upgrade head`, and start the services. Use an empty writable generated cache for the cold lane. For the warm lane, create new workspace entries again and retain the generated inputs from the first lane. The runner always submits a new entry and checks the actual release, disposition, artifact checksum and final backend validation. Scoring is a separate invocation and reads only saved predictions and independent references.

```sh
python scripts/benchmark_workspace_hybrid.py \
  --protocol scripts/hybrid_workspace_panel_v1.json --workspace-defaults \
  --worker-pid "$(cat .local/dev/worker.ready)" --output /dev/shm/hybrid-workspace

python scripts/benchmark_workspace_hybrid.py \
  --worker-pid "$(cat .local/dev/worker.ready)" --output /dev/shm/hybrid-historical

python scripts/benchmark_workspace_hybrid.py \
  --protocol scripts/hybrid_workspace_panel_v1.json --output /dev/shm/hybrid-workspace \
  --references "$refs" --usalign "$usalign" --tmscore "$tmscore"
```

The independent scorers were built from USalign revision `23f14ffcf8647f2dc1c0e01043db3a7f3a661c28`. Scoring T0815-D1 uses 4U13 chain A residues 1–106 with the two selenomethionine labels normalized to MET and the backbone coordinates unchanged. The current scorer executables and reconstructed PDB have hashes recorded in the evidence. Releases prior to v11 retain their historical notes below.

### Cold runtime configuration

Use Linux x86-64 with Python 3.12 for the measured runtime bundles. The application's `.env.example` lists the settings for the writable scientific root, the retained read-only Drive guidance index, and the optional managed startup restoration. Keep the model, BLAST executable, Swiss-Prot and the inference dependencies in separate directories under `/dev/shm`. The default Drive guidance index remains separate from the writable generated cache under `$PROTEINLAB_SCIENTIFIC_ROOT/.local/casp-automatic-v1`. A distinct database release identifier invalidates generated guidance from an earlier configured BLAST snapshot. A repeat submission after a transient preparation failure can start a fresh execution with the same seed and controls.

Set the download URLs in part order using `https://drive.usercontent.google.com/download?id=FILE_ID&export=download&confirm=t`. The managed launcher verifies the SHA-256 of each complete reassembled archive before unpacking it. Set `PROTEINLAB_CASP_BLAST_DATABASE_RELEASE=NCBI-SwissProt-2026-12-03` for the measured snapshot. Set the BLAST database prefix to the restored directory followed by `/swissprot`. The PATH-installed BLAST+ executable and the frozen Python requirements offer a direct-source runtime setup. [Frozen Python package requirements](../scripts/requirements-hybrid-runtime.txt)

| Asset | SHA-256 of complete download | Personal Drive files in order |
| --- | --- | --- |
| pinned trRosetta SavedModel | `5c3a845b42e6aef5b36e84216c5433b8f0cd7a7cb4931db43f7df9934e121498` | [model](https://drive.google.com/file/d/14Qn-asUUeyTOR9vnGml89IECTz8P-5Gc/view) |
| Swiss-Prot archive | `e589e31dc83c44830dca8bb474fd7e6c1eae37b7494817012b2af5ccfef5f1f7` | [00](https://drive.google.com/file/d/125YheiIrqMC1aomlKiaDiUaLqO_swJ3k/view) · [01](https://drive.google.com/file/d/1NYpuwIHc1CRcB7DARMfMxJRZisOkg2g8/view) · [02](https://drive.google.com/file/d/1vQGOIbiEOpXttO0I_FWXaft8BmobKORy/view) |
| BLAST+ 2.12.0 tool bundle | `0ff034b6b7c4a2c55d4c0a7ad60dda4c194f91444f92507fd33e2943b103482b` | [Ubuntu Noble x86-64 bundle](https://drive.google.com/file/d/1PcFw0a2PcbZZgsXC6zBNRuW3xFHD82VM/view) |
| TensorFlow CPU 2.21.0 and pinned dependencies | `a945d677eb653f75b27fb425630e4b38edb4d8a14872032865597e298aebb9dd` | [00](https://drive.google.com/file/d/1bDUWi6ZaZLdF_m3sCAZQP7hEm2M74ivY/view) · [01](https://drive.google.com/file/d/1aQTOu1vlj2SAcSWMc-_ZXuPJNUcMG8ZU/view) · [02](https://drive.google.com/file/d/1PpQ9aJkcjENIc-JsJ3Ef3BM2_o66kOAR/view) · [03](https://drive.google.com/file/d/1w3JAVLJEPHdTtWwnq_0DG2zf3dbUMQW5/view) · [04](https://drive.google.com/file/d/1V2hu4MStT7aQSRhtd4Ehz_erR7PoMhYE/view) |
| Workspace evidence | `9ee0fb349f8843f1f1439c5efe3a7e679f13d46ed919695ed3fd63c5c23c8b78` | [API receipts, structures, scoring and browser captures](https://drive.google.com/file/d/1rVGBL1-ow8sJvE9DdLlT9kwh4t9kEAf0/view) |
| Generated benchmark inputs | `247234965e54f2617dc52719614efb0af4fe3675d1339b25a89eef069cb0e879` | [saved alignment and geometry receipts](https://drive.google.com/file/d/110P2aIJ_M1To7YSGcoKR-qa_PW-zyqPt/view) |

Cold restore into an empty RAM directory verified all four assets. The model, database, BLAST+ runtime and TensorFlow runtime took 18.44, 30.66, 8.16 and 68.43 seconds respectively on this host. The restored BLAST+ and TensorFlow reported the measured versions. The active API and worker were restarted with this configuration. New CLN025 and villin submissions completed with valid backbones in 2.06 and 4.58 seconds. Villin reused its verified generated guidance.

The Swiss-Prot package is NCBI's database archive of UniProt-reviewed sequences. The BLAST bundle preserves Ubuntu package copyright files. The corresponding source packages are available from the Ubuntu Noble archive. Each TensorFlow dependency retains its package metadata. The Drive link used by managed runtime supports verified reads. Future submitted sequences are generated and cached on the writable scientific root. Uploading those automatically requires a privately writable Drive connection available to the worker.

### Private writeback for generated guidance

`PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT` accepts a dedicated mounted directory backed by an authenticated Personal Drive connection. Use a private destination with verified access controls. The existing public scientific-assets mount serves pinned downloads. The worker checks the private mount before reading or writing and retains its local fold path during outages.

On a local miss the worker can restore a portable ZIP containing the A3M, distributions, inference receipt and search provenance. It checks the query, model, database release, alignment digest and packet digest before recreating its local index. A missed write to the configured mount leaves a retry marker in the generated cache. The worker periodically takes one retained entry, verifies its inputs again, and attempts writeback independently of the completed fold. Pending entries share the existing cache cap and are eligible for eviction. Temporary copies and archive reads are bounded and backup operations keep time for folding. [Verified portable villin benchmark archive](https://drive.google.com/file/d/1EfxBlSDgtTACHoQuhgyck07x9aR3MVf6/view)

An isolated API and worker folded 1XOB while the private mount was unavailable. After mounting real Google Drive, the worker published the 4,360,768-byte bundle in **34.78 seconds** without a second submission. Direct Drive readback verified the alignment and distance-packet hashes. The next API request reused the original run and byte-identical validated PDB. Alignment-only recovery also passed focused regression tests. The private evidence archive `Verification/proteinlab-deferred-writeback-verification.tar.gz` has SHA-256 `d3523e73a9c32434e38b55816ecfb92ad293236abaf993742ab4209a1e88ccc4`.

The worker also saves verified search alignments on their own, so an alignment can survive a missing model or failed inference. A later worker can restore the alignment before contacting BLAST. Publication uses a temporary name followed by rename and checksum-verified readback before recording an acknowledgement. Four isolated workspace API runs used a writable local FUSE mount. The first saved the 29-row villin alignment with trRosetta unavailable. The second restored it with BLAST unavailable. The third generated and saved the distributions from the restored alignment. The fourth restored the distributions with both tools unavailable. All four passed backbone validation. The two guided runs produced byte-identical PDBs, SHA-256 `8e2d34b392295bf5ebf8b2e6c623ef31aae73425a84b83a72eb7f6435484c8cd`. [Mounted restore evidence](https://drive.google.com/file/d/1YupDIIKWvtkr99sHZDVSXAd-RnJN1Ymp/view)

The worker caps idle generated inputs at 128 MiB by default. Set `PROTEINLAB_CASP_GENERATED_CACHE_MIB` to override this limit. After each automatic Hybrid solve the worker removes the oldest unused query entries until they fit the budget. Entries held by active folds can temporarily exceed the idle budget. Set the limit to zero to remove each generated entry after its last active fold releases it. Later runs restore verified backups when available or regenerate the inputs from the configured providers. This limit applies to generated Hybrid inputs; workspace results and downloaded scientific assets have their own storage paths. Two workspace API jobs with zero retention left zero idle payload bytes. The second job restored villin guidance from a writable local FUSE mount with BLAST and trRosetta unavailable and reproduced the first PDB byte for byte. [Bounded cache evidence](https://drive.google.com/file/d/1qGJ_VMZMI76N9XKZmxU8sKZVGF2SgNbQ/view)

Automatic writeback uses a private writable mount in the Linux environment running the worker. The development host uses the owner's custom Desktop OAuth client, and rclone pins the dedicated owner-only Drive folder as its root. The application receives only that mount path through `PROTEINLAB_CASP_GUIDANCE_BACKUP_MOUNT`. Client credentials and renewable tokens stay in the owner's mode-0600 rclone config. VFS cache mode `off` streams payload reads and writes without a disk-backed VFS cache. [rclone Drive setup](https://rclone.org/drive/) · [rclone mounting](https://rclone.org/commands/rclone_mount/)

On 2026-12-08, rclone renewed an intentionally expired access token in a temporary config. Drive then confirmed the Personal account identity and the folder's owner-only write access. A write, rename and direct API readback probe passed. The managed workspace worker published a 4,360,768-byte alignment and guidance bundle for the public 108-residue 1XOB benchmark. After restarting the rclone mount, an isolated worker with an empty generated cache restored the bundle from Google Drive and rebuilt a byte-identical, validated PDB in 8.98 seconds. Mol* rendered all 108 residues in the live workspace. [1XOB experimental structure](https://www.rcsb.org/structure/1XOB)

| Authenticated verification item | SHA-256 |
| --- | --- |
| 1XOB guidance bundle | `6f035bbb5a977d42b1f3d592c24e859123d55469d357a6d15057871773b786ae` |
| Restored generated PDB | `0b73d4481efb10d860f36f59e4fe1d69f67f946f35c17a7bab3a19df91f76762` |
| Private Drive receipt and browser archive | `1d95c6a44acb8d1c73633d8e2cf9bd3b8fd56ed9576620885ece9537c3fdf9a0` |

Four authenticated mount probes on a 2.35 MB file measured 2.05–2.62 seconds for upload, 0.73–0.83 seconds for rename and 8.24–9.26 seconds for checksum readback. The three-second readback timeout could leave a completed upload unacknowledged or cause a valid backup to be skipped. Reads now have a 15-second ceiling. Publication shares one 25-second ceiling across upload, rename and verification. The available fold time can shorten either window, with a 12-second margin when budgeting transfers.

The updated isolated worker generated and published the 1XOB bundle through the real mount. A fresh worker restored it after remounting in 11.58 seconds with an empty generated cache. The alignment, learned packet and validated PDB matched the earlier managed run byte for byte. Mol* rendered all 108 residues, and the managed workspace returned to ready after deploying the fix. The private archive `Verification/proteinlab-drive-latency-verification.tar.gz` has SHA-256 `b44bfae03afb45032b5c7a19456d9de751955ecbb4641608594746cb9d6fd04b`.

Windows Task Scheduler starts the configured WSL distribution and workspace at the owner's Windows sign-in. WSL user lingering and both user service units are enabled. The logon task was started on the live Windows host, and a managed workspace service restart launched a fresh worker while the authenticated mount stayed available. Verification covered the logon action and the mount and workspace service restarts. A full Windows or WSL reboot was outside that test. Check the Google OAuth app's publishing status for unattended operation. An external app in Testing receives a seven-day refresh token for Drive scopes. [WSL systemd](https://learn.microsoft.com/en-us/windows/wsl/systemd) · [Google token expiration](https://developers.google.com/identity/protocols/oauth2/#expiration)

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

## Hybrid v12 classical consensus

Hybrid v12 enables `full_classical_consensus` by default for automatic folding. It uses the existing energy rank and trajectory-balanced consensus across all retained classical candidates. Learned pair guidance and coordinate anchors keep their existing selectors. The option is recorded in the snapshot and fallback provenance records `full-archive-consensus-v1`. V11's parameter model and stable tag remain recoverable. Migration 0027 publishes a new immutable v12 catalogue entry.

The integrated solver reproduced the earlier full-pool experiment on seeds 164297–164299. Chignolin GDT-TS was 65.00, 75.00 and 82.50, averaging 74.17 against v11's 69.17. CLN025 retained 67.50, 77.50 and 70.00, averaging 71.67. Mean Cα RMSD was 3.70 and 3.36 Å, respectively. This selection improvement satisfies the user's revised criterion for incremental gains. The earlier seven-target audit also measured a Trpzip2 regression of 55.56 to 52.08 GDT-TS, and improvements varied by target. Sampling and energy evaluation are unchanged by this release. The proposed symmetric hydrogen-bond cap remains an unimplemented hypothesis.

An isolated real API, PostgreSQL worker and Chromium Fold-button verification used new random seeds and rendered both structures in Mol*. Independent scoring against 1UAO model 1 and 2RVD model 1 gave Chignolin 80.00 GDT-TS / 3.16 Å Cα RMSD and CLN025 72.50 / 3.55 Å. Both showed ten residues and zero page errors. These single-run results supplement the paired comparison.

Guided checks compare v12 with consensus enabled and disabled using identical current inputs on T1152-D1, T1006-D1 and T0815-D1. An initial attempt to compare T1006 directly with an older archived PDB failed byte identity, so historical identity is not claimed for that input. The current 84.13 guided benchmark continues to describe the previously verified v11 cohort. The new change operates only when no pair geometry and no anchor seed are supplied.

Reproduction artifacts are staged at `/dev/shm/proteinlab-consensus-integrated`, with the frozen original controls at `/dev/shm/proteinlab-chignolin-baseline.RcTDQi`. The browser harness builds an isolated schema, migrates it, runs an API and worker from the new checkout, clicks Fold, exports the actual PDB and destroys the temporary schema. The original full-pool audit remains backed up in private Drive at `Verification/proteinlab-full-archive-consensus.tar.gz`. Score experimental coordinates only after producing the predicted artifacts.

The three guided v12 on/off pairs produced identical PDB hashes. Deployment applied only the reviewed runtime diff to the live checkout and installed the exact pinned v12 manifest. The live checkout already has its independent local `0027_unique_sequence_algorithm` migration. Its database revision was retained and the catalogue insert was applied transactionally rather than rewriting that existing migration history. A clean checkout uses the committed consensus migration. Reconcile the local migration lineage before using a blanket upgrade from that development checkout.

The managed live workspace subsequently confirmed completed v12 snapshots with the option enabled for Chignolin and CLN025. Its exported models scored 82.50 GDT-TS / 3.15 Å and 67.50 / 3.94 Å at seeds 164299 and 4324387324934191. Chromium rendered all ten residues in both saved results with zero page errors. Repeated Fold requests reused those completed v12 results. These individual outcomes show continued seed sensitivity. The original isolated integration evidence passed private Drive readback at `Verification/proteinlab-consensus-integrated.tar.gz`, SHA-256 `186c01c96048a782adcb9b92aeb314e948748d1acf721c3b42c705b51a6191fc`.
