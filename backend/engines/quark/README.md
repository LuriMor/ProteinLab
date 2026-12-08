# Original QUARK installation status

Inspected 2026-12-06. The original native QUARK program is distributed inside the [official C-QUARK 1.0 suite](https://github.com/jlspzw/C-QUARK). The [official manual](https://zhanggroup.org/C-QUARK/download/README.txt) identifies `-pipe QE` as original QUARK. Historical 2012 executable and complete-pipeline parity remain unverified.

The [public archive](https://media.githubusercontent.com/media/jlspzw/C-QUARK/master/C-QUARK-1.0.tar.bz2) is in the ignored `install/downloads/C-QUARK-1.0.tar.bz2`. Its 1,166,064,008 bytes match the upstream Git LFS SHA-256 `4a1245c7bdbd1854475f3908d697e9ab54e76dc7c147fc5c3e0dcde8407711ac`. Selected inspection files are under the repository's `.local/native-inspection/quark/package/C-QUARK-1.0/`.

`QUARKmod/QUARK_REMC` is an original x86-64 Linux executable with SHA-256 `ca62c34d47ab7944017d23c76c8e78dbe1bfc7f9e3a48d18f1215413122f4d20`. The March 30, 2021 driver uses five independent runs, 500 REMC cycles and 40 replicas, followed by `spicker50` and ModRefiner. ProteinLab uses the documented `-nmodel 1` equivalent to publish the refined top-ranked cluster model. The 2012 study used a different run count and schedule.

## Actual QE data flow

1. Run the supplied PSI-BLAST against the genuine supplied NR database to generate `psitmp.chk`, `blast.out`, `pssm.txt` and `mtx`.
2. Run the original secondary-structure predictors and accessibility/torsion/turn networks. Fragment selection consumes the PSI-BLAST checkpoint/matrix, `protein.ss2`, `sol.txt`, `phi.txt` and `psi.txt`.
3. Run original fragment selection for lengths 1–20 and derive `topdh.topdh`. The packaged `mkinputmod` defaults to its large `abs/biglib` library and `mkfragments6`; smaller original libraries are separate protocols.
4. Run `QUARK_REMC` with QE `MODE=1`, the real fragment files, secondary/turn/accessibility predictions and its original statistical tables. The QE submission driver does not supply threading restraints or a predicted `contact.map`.
5. Cluster actual trajectories with `spicker50`; reconstruct/refine `closc*.pdb` against `combo*.pdb` with the supplied `mcrefinement` and `emrefinement`. Export the resulting actual `model*.pdb` files.

The supplied all-mode wrapper launches DeepMSA and five contact predictors. The local QE adapter omits those jobs because the QE path does not consume their outputs. It runs the native stages in a private work directory and handles cancellation through ProteinLab's existing worker.

## Local setup

Place the pinned suite archive at `install/downloads/C-QUARK-1.0.tar.bz2`. Run from the repository root on Linux x86-64 with Perl and the standard native libraries installed.

```sh
.venv/bin/python backend/engines/quark/stage.py
.venv/bin/python backend/engines/quark/provision_data.py
```

- The lab's [University of Michigan NR mirror](https://seq2fun.dcmb.med.umich.edu/library/nr.tar.gz) supplies all four volumes in 4,298,215,282 compressed bytes. The verified archive SHA-256 is `29d9f82c5c12a48aa1626ef2c16f305bd47c75a3973954dbcc2b45407d9fe56d`. The BLAST alias identifies the February 28, 2013 snapshot.
- The original [fragment ZIP](https://aideepmed.com/C-QUARK/download/abs.zip) supplies the three large-library files used by QE, totaling 2,595,136,110 compressed payload bytes. The provisioner verifies their CRCs, sizes and hashes and also installs the original 85,073-sequence index for `RUN=benchmark` homolog exclusion.
- The full verified data manifest is `backend/scientific_data/quark/ready.json`. The suite and the downloaded datasets are excluded from Git. `PROTEINLAB_QUARK_ROOT`, `PROTEINLAB_QUARK_LIBRARY` and `PROTEINLAB_QUARK_NR` can relocate the verified installation.

## Licensing and readiness

The [official download page](https://www.zhanggroup.org/C-QUARK/download.html) limits free suite use to academic researchers and directs commercial use to `zhanglab@zhanggroup.org`. The included `README.txt` releases permission to use Zhang Lab programs while requiring users to obtain permissions for bundled third-party software. The project user confirmed academic use on December 6, 2026.

The bundled PSIPRED `LICENSE` treats program use as agreement to its terms. Paragraph 6 permits individual academic or commercial research and requires written permission for incorporation into commercial software. Paragraph 8 restricts commercial or fee-based services and requires attribution for permitted network use. Preserve the supplied licenses.

The installed picker failed at longer fragment lengths for 10-residue Chignolin. Native scratch uses the configured scientific root. Without an override, the local installation expects the original mounted E: image. [Scientific restore](../../../docs/SCIENTIFIC_RESTORE.md) · [Measured controls](../../../codex/logs/scientific-folding/native-classical-integration.md)
