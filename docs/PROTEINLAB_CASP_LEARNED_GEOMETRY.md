# ProteinLab-CASP learned pair geometry

For the Hybrid v9 application, see [guided inputs, sequence-only defaults and verified benchmark parity](PROTEINLAB_CASP_APP_GUIDANCE.md).

Hybrid v6 adds distribution-seeded initialization to this scoring method. [Hybrid v6 algorithm and assessment](PROTEINLAB_CASP_PAIR_EMBEDDING.md)

Hybrid v5 can guide the existing search with sparse trRosetta v1 distance and orientation distributions. In **Advanced**, set **Learned pair geometry** to true. The optimizer reports the restraint source and the number of admitted pairs. Exact-target anchor fitting, when explicitly enabled, takes precedence. The existing reference queue still provides independent ESMFold and AlphaFold DB comparisons. The geometry mode runs only when an exact-sequence distribution packet is available on E:.

## Matched accuracy

All rows use the same fixed sequence, experimental coordinates and Cα mask for every value in a row. Rosetta and QUARK ran their own scientific inputs and budgets. The ProteinLab ablation uses three seeds, 512 scoring evaluations, eight trajectories, the same experimental fragments and the same local secondary predictions for every arm. The native structure enters the independent TM-score and US-align assessment only after the candidate export is sealed.

| Target | Classical v4 control | Hybrid learned distance | Hybrid learned distance and orientations | Rosetta Abinitio | Local QUARK QE | Historical classical context |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| T1152-D1 | 29.89 | 35.69 | **40.94** | 33.70 | 62.50 | No verified classical submission in the archive audit |
| T1006-D1 | 28.57 | 28.68 | 26.84 | 30.84 | In flight at audit | YASARA template modeling and MD, 99.03 |
| T0815-D1 | 16.91 | 16.91 | 18.16 | 21.93 | In flight at audit | Robetta RosettaCM, 88.68 |

On T1152 the full learned-geometry arm averaged 46.01 best-retained GDT-TS and retained a 50.54 model in one seed. Its mean selected result exceeds local Abinitio on that target. Across the two hold-outs, mean selected GDT-TS changed from 22.74 to 22.50. Learned geometry is opt-in because the gain did not transfer to both targets. Matching assessment masks supports comparison of structural accuracy across workflows. Template-supported and coordinate-guided results have different biological inputs. The separate four-target CPU replay raised the reference-free v4 mean from 19.03 to 20.17 with zero selected native long-range contacts. [Same-mask details and run state](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-prospective-v4/SAME_MASK.md) · [Four-target v4 replay](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-prospective-v4/REPORT.md)

### Other controlled mechanisms

- Full modern UniRef alignments raised top-half-length mean-field coupling precision at ≥12 residues separation and Cα distance <8 Å from 10/38 to 23/38 on T1006 and from 8/53 to 20/53 on T0815. The source service did not identify its database snapshot. We froze ranks and fold protocols before comparing against experimental structures. [T1006 precision](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-uniref-original-holdouts-v1/T1006-D1/precision.json) · [T0815 precision](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-uniref-original-holdouts-v1/T0815-D1/precision.json)
- The simultaneous torsion-geometry fitter reached 15/23 ranked evolutionary contacts in a valid T1152 trial. In a matched total-budget fold, restrained seed fitting selected 33.70 GDT-TS versus 34.96 with the restraint score alone. Fitting seeds against learned distances before optimizing learned orientations selected 36.59 versus 40.94 on T1152. Both fitting variants remain experimental. [Simultaneous contact fit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-contact-seeds-v1/accuracy.json)
- On the T1152 Classical v4 archive, source-matched Rosetta centroid `env + cbeta` selected 35.14 GDT-TS versus the deployed 30.44 and best retained 37.86. Its within-seed score correlation with GDT-TS was −0.84 versus −0.69 for the unrestrained CASP score. The same subtotal performed worse than the original choices in the two exact-target guided archives. This is a one-target reranking result and the new geometry mode uses the existing molecular objective. [Fixed-coordinate score audit](/mnt/proteinlab-ssd/.local/evidence/proteinlab-casp-t1152-term-audit-v1/REPORT.md)

## Restraint implementation and cost

The model supplies a categorical Cβ distance and three relative angular distributions. The engine admits up to 2N ordered residue pairs at sequence separation ≥6 with at least 0.5 predicted probability inside 12 Å. It scores a radial-background distance log ratio and the ω, directed θ and directed φ log likelihoods with sufficient predicted mass. Distance terms use linear interpolation and the angular terms use periodic or reflected cubic interpolation. The distance tails and angular interpolation are ProteinLab choices. The Cβ positions use the existing CCD backbone frame and a virtual alanine Cβ for glycine. No AI structures or templates participate in this mode. The regular molecular terms, hard backbone exclusion, stochastic moves and archive selection use ProteinLab's implementation. [Original trRosetta study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6983395/) · [C-QUARK contact restraint experiments](https://www.nature.com/articles/s41467-021-25316-w) · [D-QUARK distance and orientation approach](https://zhanggroup.org/D-QUARK/about.html)

For P admitted pairs and a candidate batch of size B, the per-batch term uses O(BP + BN) operations and temporary storage. Angular coefficients depend on a fixed 24-bin grid. The input network still emits dense O(N²) distributions. Offline inference is separate from the molecular budget. With four CPU threads and up to 3,072 rows, the three observed inference times were 29.45, 11.40 and 15.00 seconds. CUDA ran the molecular score during the controlled folding trials. These timings cover different workloads and establish no end-to-end speed claim.

## Reproduce or provision

The validated SavedModel is the MIT-licensed Rosetta Commons `trRosetta/model_v1/saved_model.pb` at SHA-256 `5c3a845b42e6aef5b36e84216c5433b8f0cd7a7cb4931db43f7df9934e121498`. Keep its runtime, weights, MSA and generated packets on the scientific volume. The command needs the optional TensorFlow CPU runtime only for the offline inference process. The worker uses the verified cached packet with its existing Python numerical libraries. [Published model](https://github.com/RosettaCommons/tensorflow_graphs/tree/master/trRosetta) · [TensorFlow CPU release used in the trials](https://pypi.org/project/tensorflow-cpu/2.21.0/)

```sh
PYTHONPATH="$e_runtime" .venv/bin/python scripts/infer_casp_pair_geometry.py \
  --msa "$aligned_query" --model "$saved_model_dir" --output "$output_dir"
.venv/bin/python scripts/cache_casp_pair_geometry.py --fasta "$query_fasta" \
  --packet "$output_dir/distributions.npz" --receipt "$output_dir/prediction.json"
```

The E: cache checks the exact query and the model, alignment and distribution identities and stores only an index reference to the output. The inference command outputs four probability tensors. The established Hybrid policies handle missing or rejected cached input. The v5 audit used an E: index containing the three original benchmark targets. All nine integrated orientation-mode runs reproduced the selected and retained PDBs byte-for-byte. The tracked inference command reproduced all four T1152 tensors exactly. The managed CUDA worker also completed live 96-evaluation folds for T1152 and T1006 using 92 and 154 admitted pairs, respectively. Both backbones validated and their saved structure and report downloads passed verification.

| Evidence directory on `/mnt/proteinlab-ssd/.local/evidence/` | Receipt and SHA-256 |
| --- | --- |
| `proteinlab-casp-learned-geometry-T1152-D1-v1` | `accuracy.json` `4cd6c688918d39977b45fcd4508b5a8d9c9606b5136bb190556b764782a97139` |
| `proteinlab-casp-learned-geometry-T1006-D1-v1` | `accuracy.json` `f488c33cb7df5105c7e5d3c97412902e997be78cdef6da32d23892cfcc040390` |
| `proteinlab-casp-learned-geometry-T0815-D1-v1` | `accuracy.json` `260c11c4d380c6f45c8ea6d058e1644357309bc5da10b9855ed6c22ba7e06d04` |
| `proteinlab-casp-trrosetta-geometry-v1` | `integration-replay.json` `628e8f07fc57690670bfa2be8b5886c7b615997f47e642948963ede33dd2281b` |
| `proteinlab-casp-trrosetta-geometry-v1` | `live-v5.json` `cca9127d99f12479e5eb7c60bb8d7e5a472525c57a599ae78b7b1bd0b5c947f3` |
| `proteinlab-casp-prospective-v4` | `same-mask-comparisons.json` `de076e02d213b258c79af8a0339cde288e877a7ed33810ba3d53e2e66141d60d` |
| `proteinlab-casp-t1152-term-audit-v1` | `evaluated.json` `548c1a9907cc5d71b97c706839d92843baaf6c95d788b84e00503f6aaee92eb4` |
