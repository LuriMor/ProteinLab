# RosettaCM (Template-Based)

The local sequence-only adapter searches a pinned seven-chain experimental library with HHsearch 3.3.0 from HH-suite. It applies Rosetta 3.15 partial threading, hybridizes the aligned coordinates with native 3- and 9-residue fragments, and refines each decoy with dual-space FastRelax using REF2015-cartesian weights. The lowest final REF2015 score selects the result. ProteinLab preserves the native PDB alongside canonical backbone PDB and mmCIF exports. HHsearch hit probabilities describe sequence homology.

## Local installation

The ignored directory `backend/engines/rosettacm/install/` contains original HH-suite and the two RosettaCM executables. The ignored directory `backend/scientific_data/rosettacm/` contains the retrieved PDB files and generated template library. The API and worker run the installed tools locally. Network access is only used during provisioning.

1. Provision the shared Rosetta 3.15 database, VALL, PSIPRED and native fragment picker. Keep the same verified amd64 OCI application layer for step 3. [Rosetta installation](../rosetta/README.md)
2. Download the original HH-suite 3.3.0 AVX2 Linux release. Verify the archive SHA-256 `dade5d207820e3c96ddd29b6cbd3b3d525326315a8733c7ae27154bde2dbb065`. Extract its top-level contents into `install/hhsuite/`. [HH-suite release](https://github.com/soedinglab/hh-suite/releases/tag/v3.3.0)
3. Extract `usr/local/bin/partial_thread`, `usr/local/bin/partial_thread.default.linuxgccrelease`, `usr/local/bin/rosetta_scripts`, and `usr/local/bin/rosetta_scripts.default.linuxgccrelease` from the shared Rosetta OCI layer into `install/bin/`. Copy or symlink the shared Rosetta `lib*.so` files beside them in `install/bin/`. The executables locate these shared libraries through their origin-relative library search paths.
4. From the repository root, run the preparation script below. It retrieves the pinned source files from RCSB PDB, takes the first experimental model and selected author chain, and builds reproducible coordinate, HHM, A3M, and CS219 assets using the installed HH-suite.

```sh
.venv/bin/python backend/engines/rosettacm/prepare_library.py
```

The runtime verifies executable and data checksums before registering the engine. `PROTEINLAB_ROSETTA_CM_ROOT` and `PROTEINLAB_ROSETTA_CM_LIBRARY` relocate the same pinned release. `PROTEINLAB_ROSETTA_ROOT` relocates the shared Rosetta installation.

## Template coverage

The installed library `rcsb-small-domain-demo-v1` was selected to exercise several small protein families. Its manifest records per-source and per-coordinate hashes and the sequence used to generate each profile. Each profile and query starts from one sequence. The adapter retains up to the requested number of hits at HHsearch probability ≥90%, E-value ≤0.01, and query coverage ≥65%. An uncovered sequence receives a no-template match error. The seven experimental structures are [1FEX](https://www.rcsb.org/structure/1FEX), [1PGA](https://www.rcsb.org/structure/1PGA), [1YRF](https://www.rcsb.org/structure/1YRF), [2IGD](https://www.rcsb.org/structure/2IGD), [2JOF](https://www.rcsb.org/structure/2JOF), [2PTL](https://www.rcsb.org/structure/2PTL), and [2RVD](https://www.rcsb.org/structure/2RVD).

The public HH-suite PDB70 archive advertises the March 2022 build at 27 GB compressed. Expanding coverage requires a separately versioned immutable search index, an explicit profile-to-experimental-coordinate mapping and locally installed template coordinates. A wider evolutionary search would also require a sequence-profile database and profile-building configuration. [HH-suite databases](https://wwwuser.gwdg.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/)

The upstream protocols and archive are documented by [HH-suite](https://github.com/soedinglab/hh-suite/wiki), [RosettaCM](https://docs.rosettacommons.org/docs/latest/application_documentation/structure_prediction/RosettaCM), [Rosetta Hybridize](https://docs.rosettacommons.org/docs/latest/scripting_documentation/RosettaScripts/xsd/mover_Hybridize_type), and [wwPDB](https://www.wwpdb.org/ftp/pdb-ftp-sites).
