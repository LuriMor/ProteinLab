# Local Rosetta 3.15

ProteinLab runs Rosetta's native bounded fragment picker and `AbinitioRelax` with FastRelax. Its sequence-only profile runs the upstream PSIPRED 4.1 single-sequence workflow locally. The fragment picker uses the RosettaCommons BestFragmentsProtocol weights for Ramachandran and secondary-structure agreement with 200 fragments of each length per position. It omits the demo's zero-weight native RMSD diagnostic. The default gives AbinitioRelax ten decoys and a tenfold cycle multiplier and selects the successful relaxed decoy with the lowest reported REF2015 score. Rosetta defines the search, scores and refinement. [BestFragmentsProtocol](https://docs.rosettacommons.org/demos/latest/public/fragment_picking/README) · [AbinitioRelax](https://docs.rosettacommons.org/docs/latest/application_documentation/structure_prediction/abinitio-relax)

This profile uses single-sequence secondary-structure prediction, with the upstream `use_filters false` protocol setting. The historical CASP and homology-profile configurations used other inputs and budgets. The current policy allows 30 minutes for fragment picking, folding and refinement by default. The app retains the full native Rosetta PDB and exports the same backbone coordinates as its usual PDB and mmCIF. Rosetta's final reported score uses Rosetta Energy Units.

Keep the native installation in the ignored `install/` directory, or set `PROTEINLAB_ROSETTA_ROOT` before starting the API and worker. The pinned Linux x86-64 installation occupies approximately 3.9 GiB. The 10-, 20- and 36-residue verification runs peaked at 3,229,668 KiB resident memory. The adapter checks the official runtime manifest, executable and key library hashes, and the VALL, REF2015 and PSIPRED parameter files.

```text
install/
  bin/AbinitioRelax
  bin/fragment_picker
  bin/lib*.so
  database/
  rosetta-image-manifest.json
  vall.jul19.2011.gz
  psipred/bin/{seq2mtx,psipred,psipass2}
  psipred/data/{weights.dat,weights.dat2,weights.dat3,weights_p2.dat}
```

- Use the [RosettaCommons 3.15 OCI image](https://hub.docker.com/r/rosettacommons/rosetta) at Linux amd64 manifest `sha256:588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064`. Retain the original manifest bytes as `rosetta-image-manifest.json`. Copy the two executables, their symlink targets and shared libraries from `/usr/local/bin`. The image's `/usr/local/database` points to the database under `/usr/local/lib/python3.8/dist-packages/pyrosetta/database`; copy the directory contents. The extracted executables in this image run single-threaded. Use is subject to the [Rosetta Software Non-Commercial License](https://github.com/RosettaCommons/rosetta/blob/v3.15/LICENSE.md).
- Download [RosettaCommons VALL July 2011](https://raw.githubusercontent.com/RosettaCommons/tools/main/fragment_tools/vall.jul19.2011.gz) as published. The gzip is 466,540,884 bytes, SHA-256 `ed2ccbfae074fe5c7a5b2d401cf836495d14b3ca40085a30e6418e0eb6cc2712`.
- Build [PSIPRED 4.1 at aba0c2a0](https://github.com/psipred/psipred/tree/aba0c2a0caf88174c59959ee3fd0466da235eec9) with `make -C src` and `make -C src install` in the upstream checkout. Copy its `bin/` and `data/` directories into `install/psipred/`.
