# Restore ProteinLab scientific inputs without E:

## Drive archive recovery, 2026-12-08

The lost E: filesystem is not required to restore published inputs. The current recovery inventories pinned source archives separately from generated E-only reports, caches and experiment outputs. Existing verified Drive backups are preserved. New native tool/data backups are private in the user's Personal My Drive root, with a single recovery index linking each asset's parts; the private index URL is recorded in the local agent session. Original coordinates, numerical data, source notices and Git history have separate verified preservation archives.

Completed the 16 queued source/preservation assets: **10,839,954,255 bytes across 117 verified parts**, with no blocked source in that inventory. These include C-QUARK, the original February 2013 NR snapshot, all three QUARK compressed library members, the benchmark sequence span/manifest, Rosetta 3.15, full VALL, PSIPRED, HH-suite, AAindex3, the MJ paper, Top2018 measurements and the surviving-document bundle. Every complete asset matched its recorded full SHA-256. Missing unique historical outputs remain separately documented; this count is not a claim that every E: file was recovered.

Large originals are transferred in 96 MiB parts because the connected upload path has a 100 MiB upstream materialization limit. At most two payload parts are staged in RAM concurrently. Every part must match Drive's computed SHA-256, MD5 and size, with owner-only permissions, before its temporary staging file is removed. The source archive is marked complete only after its full SHA-256 matches the documented original. This is a source-file recovery, not a reconstruction of the entire old ext4 disk image.

Download the private index and the desired asset's parts through your Drive account. The restore helper refuses incomplete assets, checks ordering and every part hash, verifies the full original hash, and never overwrites an existing output. Native QUARK library members can also be expanded with their original size and SHA verified. Choose healthy storage for the output; reconstruction is not performed automatically into RAM.

```sh
.venv/bin/python scripts/restore_drive_backup.py --index recovery-index.json --list
.venv/bin/python scripts/restore_drive_backup.py \
  --index recovery-index.json --asset QUARK-allfeat.lib.deflate \
  --parts /path/to/downloaded-parts --output /path/to/healthy/quark-data --expand
```

For tar/gzip engine distributions, reassemble the archive and use the existing source-pinned installer. A copy of the original downloaded archive preserves embedded licenses and executable modes. Regenerating an experiment or an audit is distinct from recovering its original bytes; a URL cited as an input source does not mean a generated report is downloadable there.

The private recovery folder groups each asset's parts together. Download the desired asset folder, extract Drive's transport ZIP, and preserve the part filenames. If a download client adds `.bin` to a part, remove that suffix before running the helper. The recovery index and restore helper are stored alongside the asset folders. This archive store is separate from the individually indexed files used by the live read-only runtime.

When preparing a fresh native installation on healthy Linux storage, these verified original files can seed the existing installers under their expected names:

| Recovery asset | Installer source filename |
| --- | --- |
| `Rosetta-3.15-OCI-manifest.json` | Rosetta source directory: `manifest.json` |
| `Rosetta-3.15-layer.tgz` | Rosetta source directory: `rosetta-layer.tgz` |
| `vall.jul19.2011.gz` | Rosetta source directory: same filename |
| `psipred-4.1-aba0c2a0.tar.gz` | Rosetta source directory: `psipred.tar.gz` |
| `hhsuite-3.3.0-AVX2-Linux.tar.gz` | Rosetta source directory: `hhsuite.tgz` |
| `C-QUARK-1.0.tar.bz2` | QUARK `install/downloads/`: same filename |
| `NR-2013-02-28.tar.gz` | QUARK `install/downloads/publisher-nr.tar.gz` |
| `QUARK-{allfeat.lib,allinfomtx.lib,new_cullpdb}.deflate` | QUARK `install/downloads/abs-qe-members/`: remove the `QUARK-` prefix |
| `QUARK-benchmark-seq-zip-span.bin` | QUARK `install/downloads/abs-qe-members/benchmark-seq-zip-span.bin` |

Use `scripts/restore_rosetta.sh SOURCE_DIRECTORY` and the existing QUARK stage/provision scripts after configuring the healthy scientific root. QUARK provisioning still requests small publisher metadata and ZIP-header ranges even when complete payloads have been restored; this is not a fully offline installation recipe. Retain the recovered archives and original receipts. No native installation or managed service is switched by the backup helper.

The primary-source preservation bundle contains 152 files whose bytes match their documented SHA-256 and lengths: 151 original publisher downloads or surviving original source members, plus one 166-byte audit reconstructed exactly from recorded JSON fields. All 152 archive members passed extraction and hash verification; the finished archive also matches Drive's computed SHA-256 and size. The audit's cited URL identifies its input dataset, not a downloadable copy of the audit.

A real authenticated private Drive download of the QUARK `new_cullpdb` backup passed archive reassembly and native expansion with the original expanded SHA-256. Native engine readiness and experimental accuracy remain separate from successful archive preservation. Earlier dated inventory notes below describe historical observations; the current private recovery index supersedes their missing-archive status.

The Hybrid recovery uses the separately verified Drive runtime index described in [Hybrid application guidance](PROTEINLAB_CASP_APP_GUIDANCE.md#restored-drive-backed-hybrid-2026-12-08). Its small input mount uses a 16 MiB data cache and leaves native storage separate. The v10 recovery preserved numerical behavior and made requested missing guidance fail explicitly; subsequent automatic preparation is documented in the guidance page. Ordinary cached folds need SciPy, but do not load the temporary TensorFlow recovery runtime.

## Read-only Google Drive runtime

Verified [package index](https://drive.google.com/file/d/1zW0fhsm4P5B4YiZu5hyihWO5Rx7slZy1/view) and [SHA256SUMS](https://drive.google.com/file/d/1wXNFqMuwnr-oywKcb5J4dcAAUyLvrX1O/view) include the four original backups and the added [runtime adapter source](https://drive.google.com/file/d/1EObPe8LvJ6onSsNHLkxGJZ3BriMbG8Fo/view). Every archive and both metadata files passed anonymous download-back SHA-256 comparison.

`scripts/drive_assets.py` adds an optional read-only filesystem for public Drive
raw files. The payload cache defaults to 64 MiB and reads verified 1 MiB blocks
on demand, with LRU eviction. It does not preload the scientific library or
write downloaded payloads. Index metadata (limited to 64 MiB), native-engine
working memory, temporary outputs and reclaimable kernel pages are additional
memory use. Internet access is required for uncached reads. Checksum failures,
missing public access, ignored range requests and incomplete transfers fail
closed; they do not become algorithm inputs.

The native engines, MJ loader and optional CASP input readers can resolve their
existing relative paths through `PROTEINLAB_SCIENTIFIC_READ_ROOT`. Writable
scratch and generated caches remain under `PROTEINLAB_SCIENTIFIC_ROOT`. The
runtime mount has no upload, delete or sharing operations. Existing scientific
digests and QUARK completeness checks remain in force.

Before activation, upload individually addressable permitted files and create
an index mapping each relative path to its observed Drive file ID. A `.tar.gz`
backup alone is not a randomly addressable runtime library. Use the separate
four-chain benchmark and seven-chain app paths below; never merge the trees.
Keep restricted dependencies as acquisition recipes unless the applicable
license permits the intended sharing. No restricted payloads have been
published. Public PDB-derived libraries can be indexed separately.

The connected Drive tools cannot enable “Anyone with the link” sharing; set
the approved runtime files to Viewer using Drive's General access control.
The application does not need the chat connector's credentials to read public
files. For public downloads requiring an API key, set
`PROTEINLAB_DRIVE_API_KEY`; it is used only with Google's media endpoint.

```bash
# Optional FUSE binding; keep its installation and payloads in temporary RAM.
PIP_CACHE_DIR=/dev/shm/proteinlab-pip-cache .venv/bin/python -m pip install \
  --only-binary=:all: --require-hashes --target /dev/shm/proteinlab-drive-tools \
  -r scripts/requirements-drive.txt

# mapping.json is {"relative/path": "verified_Drive_file_ID", ...}.
# Include relative symlink paths with null IDs; their targets stay in the index.
.venv/bin/python scripts/drive_assets.py index \
  --source /existing/scientific/root --mapping /dev/shm/mapping.json \
  --output /dev/shm/drive-assets.json

# Use the exact index SHA-256 printed by the preceding command.
PYTHONPATH=/dev/shm/proteinlab-drive-tools:src .venv/bin/python scripts/drive_assets.py mount \
  --index /dev/shm/drive-assets.json --sha256 "$verified_index_sha256" \
  --mountpoint /dev/shm/proteinlab-drive-assets --cache-mib 64
```

The mount command runs in the foreground in a separate terminal. Configure
future managed app starts only after the mounted assets pass their existing
engine validators:

```bash
mkdir -p /dev/shm/proteinlab-runtime
export PROTEINLAB_SCIENTIFIC_READ_ROOT=/dev/shm/proteinlab-drive-assets
export PROTEINLAB_SCIENTIFIC_ROOT=/dev/shm/proteinlab-runtime
# The same two variables can be set in .env for scripts/dev.py.
```

No existing services were restarted for this implementation. A real FUSE smoke
with controlled inputs passed native ELF execution, memory mapping, seek,
relative symlinks and write rejection. This verifies the adapter, not live Drive
runtime readiness. Live public-range reads passed for all 30 indexed runtime files, including the
1,283,040-byte four-chain source PDB read in separate verified blocks. The real
HHsearch preparation helper used the mounted seven-chain library and recovered
1fex_A with 100% probability and full query coverage. A subsequent 59-residue normal direct Classical fold also completed with 128 CPU
evaluations, seed 20261208 and valid selected geometry. It used the Drive-backed
template library plus existing native executables and pinned MJ data. These are
operational checks, not experimental accuracy or complete native Rosetta/QUARK
runs. The existing managed instance was left running without configuration
changes. Full QUARK readiness remains outstanding. See the verified
[runtime evidence](https://drive.google.com/file/d/1-okqlqG9O5ZvnGQt0hS9E897drf1q3QB/view).

Use an existing Linux filesystem that preserves executable modes, symlinks, and case-sensitive filenames. Choose a path without spaces for the original QUARK tools. For a separately mounted disk, put the scientific root **inside** the mount so that its directory disappears if the disk is unmounted. The storage guard checks path containment, filesystem identity, writability, and free blocks. The default configuration still verifies the original E: loop mount.

## Runtime requirements

| Algorithm or feature | Required inputs | Optional inputs |
| --- | --- | --- |
| SA, GA, REMC, staged Hybrid | Pinned Miyazawa–Jernigan table from the installer, bundled energy constants, chemistry, backbone geometry and Ramachandran counts. Hybrid's atomic refinement uses bundled rotamers. | Independent result comparison remains available through the reference provider. |
| ProteinLab-CASP Classical | The same checked energy and geometry inputs, including bundled torsion priors and rotamers. | Empirical fragment v2 library, exact-query retained alignments, local PSIPRED and shallow seven-chain HHsearch. Torsion priors supply the fragment fallback. |
| ProteinLab-CASP Hybrid | The Classical base. | Versioned learned pair-geometry packets and, when requested and eligible, an exact AI reference. Guidance can fall back to Classical. Research-only model weights, prepared fragment banks and experiment archives are independent assets. |
| Rosetta Abinitio | Rosetta 3.15 binaries, shared libraries, runtime and scoring database, full July 2011 VALL, and PSIPRED 4.1. | Historical benchmark inputs are separate from the app. |
| RosettaCM | Shared Rosetta installation, native partial threading and RosettaScripts, HH-suite 3.3.0 AVX2, and the pinned seven-chain app library. | The retrospective four-chain CASP library is separate and has different coverage and provenance. |
| QUARK QE | All 569 verified staged C-QUARK 1.0 assets, the original QE fragment closure and publisher February 2013 NR with its verified receipt. | The original 85,073-entry SEQ index is needed for benchmark homolog exclusion and is included by the provisioner. |
| Saved projects and AI references | PostgreSQL and saved artifacts under the checkout. AI reference fetch uses exact AFDB lookup followed by ESMFold on a verified miss. | Existing reference cache. |

[Scientific asset inventory](PROTEINLAB_CASP_RESOURCES.md) · [Historical CASP benchmark](CASP_BENCHMARK.md)

## Restore and start

Set `proteinlab_volume` to the mounted Linux filesystem selected for recovery. Check the physical host's free space separately for a sparse WSL virtual disk. The historical native/data footprint was tens of GiB including retained download ranges. Restore one engine at a time and check available space before QUARK provisioning.

```bash
mountpoint -q "$proteinlab_volume" || exit 1
df -h -- "$proteinlab_volume"
export PROTEINLAB_SCIENTIFIC_ROOT="$proteinlab_volume/proteinlab-science"
mkdir -p -- "$PROTEINLAB_SCIENTIFIC_ROOT"

# Run from the ProteinLab checkout with its locked environment installed.
.venv/bin/python scripts/acquire_phase5_data.py --mj-only --download
scripts/restore_rosetta.sh
.venv/bin/python backend/engines/rosettacm/prepare_library.py
```

The Rosetta installer can also take a directory of existing publisher archives. It verifies the sources before extracting the executables and database and builds PSIPRED from its pinned source. It keeps the shared libraries as relative symlinks. The supported checkout reset only needs a new scientific root and the original project database and artifacts.

| Publisher archive | Version and SHA-256 | Extraction or installation |
| --- | --- | --- |
| `manifest.json` | Rosetta 3.15 Linux amd64 OCI. `588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064` | Rosetta `install/rosetta-image-manifest.json` |
| `rosetta-layer.tgz` | Rosetta 3.15 application layer, 2,105,356,532 bytes. `d7bdf273f2aa08ed96b82b90ef632b432ed8f61acd82d43e1a7329860ee19c27` | `backend/engines/{rosetta,rosettacm}/install`. The restore script selects executables, shared libraries and the database. |
| `vall.jul19.2011.gz` | July 2011 full VALL, 466,540,884 bytes. `ed2ccbfae074fe5c7a5b2d401cf836495d14b3ca40085a30e6418e0eb6cc2712` | Rosetta `install/vall.jul19.2011.gz` |
| `psipred.tar.gz` | PSIPRED 4.1 source at `aba0c2a0`. `b7e4d0adeb65b677161b94f4e027244917ee0a6f2ab441e364d59068b1b00dc9` | Build into Rosetta `install/psipred/` |
| `hhsuite.tgz` | HH-suite 3.3.0 Linux AVX2. `dade5d207820e3c96ddd29b6cbd3b3d525326315a8733c7ae27154bde2dbb065` | RosettaCM `install/hhsuite/` |
| `C-QUARK-1.0.tar.bz2` | Publisher suite, 1,166,064,008 bytes. `4a1245c7bdbd1854475f3908d697e9ab54e76dc7c147fc5c3e0dcde8407711ac` | `backend/engines/quark/install/C-QUARK-1.0/` via `stage.py` |
| `nr.tar.gz` | Publisher NR dated 2013-02-28, 4,298,215,282 bytes. `29d9f82c5c12a48aa1626ef2c16f305bd47c75a3973954dbcc2b45407d9fe56d` | `backend/scientific_data/quark/nr/` via `provision_data.py` |
| Original QUARK fragment ZIP ranges | Provisioner verifies the original ZIP layout and CRCs, three pinned expanded member hashes and the SEQ member manifest. | `backend/scientific_data/quark/abs/` via `provision_data.py` |

The restore script and engine READMEs record direct publisher URLs and license terms. Obtain Rosetta directly under the applicable license. The MJ installer checks the pinned AAindex source and output digests. [Rosetta license](https://github.com/RosettaCommons/rosetta/blob/v3.15/LICENSE.md) · [QUARK sources and terms](../backend/engines/quark/README.md)

```bash
quark_downloads="$PROTEINLAB_SCIENTIFIC_ROOT/backend/engines/quark/install/downloads"
test -d "$PROTEINLAB_SCIENTIFIC_ROOT" || exit 1
mkdir -p "$quark_downloads"
curl --fail --location --retry 2 \
  https://media.githubusercontent.com/media/jlspzw/C-QUARK/master/C-QUARK-1.0.tar.bz2 \
  -o "$quark_downloads/C-QUARK-1.0.tar.bz2.part"
printf '%s  %s\n' 4a1245c7bdbd1854475f3908d697e9ab54e76dc7c147fc5c3e0dcde8407711ac \
  "$quark_downloads/C-QUARK-1.0.tar.bz2.part" | sha256sum --check
mv -T --no-clobber "$quark_downloads/C-QUARK-1.0.tar.bz2.part" "$quark_downloads/C-QUARK-1.0.tar.bz2"
.venv/bin/python backend/engines/quark/stage.py
.venv/bin/python backend/engines/quark/provision_data.py
```

Record the same absolute `PROTEINLAB_SCIENTIFIC_ROOT` in the checkout's `.env` for future managed starts. Use the exported setting for provisioning commands as well. When switching an existing instance, wait for active jobs to finish before stopping it.

```bash
.venv/bin/python scripts/dev.py stop
.venv/bin/python scripts/dev.py start
curl --fail http://127.0.0.1:5174/api/ready
curl --fail http://127.0.0.1:8000/v1/algorithms
```

For a packaged seven-chain library, verify the manifest and archive before extracting into the scientific root on Linux. The archive contains only relative paths. Then use the library preparation command above for a separate byte-for-byte rebuild check.

```bash
sha256sum --check SHA256SUMS
tar -xzf rosettacm-seven-chain-v1.tar.gz --no-same-owner -p -C "$PROTEINLAB_SCIENTIFIC_ROOT"
```

## Recovery evidence, December 8, 2026

The MJ installer reproduced `a2d7ad24f8116f953aa834903cb7372faf9a4a1d0cf616d50d91352e5f6bf6f6`. The seven-chain library rebuilt byte for byte with manifest SHA-256 `ce44d59cf4adc89136b1569b7bfa5f122e5ce06b6aa8b2fdb1e90521928f4e62`. Rosetta and RosettaCM passed the runtime validators with E: absent. The upstream C-QUARK archive and 569 staged engine files verified in temporary memory-backed storage.

The managed app completed new Chignolin smokes with seed `20261208`: SA, GA, REMC, staged Hybrid, Rosetta Abinitio, RosettaCM, ProteinLab-CASP Classical and ProteinLab-CASP Hybrid. Every output download matched its recorded size and SHA-256. ESMFold v1 returned a ready reference for the same sequence. Three previous saved runs also served all nine recorded artifacts. These are operational results. No historical CASP predictions were rerun or rescored.

The four-chain benchmark library was subsequently recovered under `/home/tai/proteinlab-science/.local/evidence/casp-panel-prep-v1/`. Its manifest SHA-256 is `e0f13a3aac1e4249c329a0df562ac2a64f59804136342361c5760471cae56b72`. All four source PDBs, four extracted coordinate files and six HH-suite profile files matched their manifest hashes in a fresh verification. The user reports that the rebuilt manifest matches the original checksum. Its source pins also survive in `docs/benchmarks/rosettacm-casp-template-set-v1.json`. Keep this benchmark library separate from the seven-chain app library. The frozen protocol, empirical fragment file, alignment receipts, learned geometry packets and prior research evidence remain unavailable in the checked surviving locations.


## Backup verification follow-up, December 8, 2026

The existing recipes/evidence and seven-chain archives in `/home/tai/proteinlab-science/backup-2026-12-08/` passed their original SHA-256 checks and a fresh extraction readback in RAM. The separately added `rosettacm-four-chain-benchmark-v1.tar.gz` passed the same content, file-mode and symlink checks. It contains relative paths beginning `.local/evidence/casp-panel-prep-v1/`. `recovery-inventory.json` records the inspected paths and local checks; it is not a remote completion receipt.

Extract the seven-chain and four-chain packages into the selected scientific root, preserving their separate relative directories. The exact recovered paths are:

- Seven-chain app library: `$PROTEINLAB_SCIENTIFIC_ROOT/backend/scientific_data/rosettacm/library/`.
- Four-chain benchmark library: `$PROTEINLAB_SCIENTIFIC_ROOT/.local/evidence/casp-panel-prep-v1/hhsuite-library/`.
- Four-chain pinned source PDBs: `$PROTEINLAB_SCIENTIFIC_ROOT/.local/evidence/casp-panel-prep-v1/candidate-templates/`.
- Recipes/evidence archive: extract into a separate review directory, for example `/dev/shm/proteinlab-restore-review/`; review before copying scripts into a checkout.

Use `tar -xzf PACKAGE --no-same-owner -p -C DESTINATION` after validating its SHA-256. New asset staging must follow the user's latest Drive-only direction; temporary RAM verification is permitted. Do not provision into the C:-backed WSL root or C:/D: mounts. Existing source assets and services remain intact.

All 85,073 QUARK benchmark SEQ FASTAs in `/dev/shm/proteinlab-quark-fragments/backend/scientific_data/quark/abs/biglib/SEQ/` passed size and SHA-256 comparison to the manifest (`1d5e90cab600ac29100b57f23ce8a47951797eb7f96a5763fa2d49a230b68af3`). The exact publisher ZIP span also matched its pin (`7f6092d3f39c9cb67bf36d0aaa709a2d02a390d3cf915a3e897258f0a9f51cb3`). A second SEQ tree exists in the configured scientific root; this follow-up independently checked the RAM tree. The full C-QUARK suite no longer survives in the inspected RAM location; the on-disk suite archive is partial. `allfeat.lib` and `allinfomtx.lib` have incomplete cached download ranges. No complete February 2013 NR snapshot was found. Preserve these originals; none is a verified complete QUARK runtime.

The requested Drive folder is `16BwoUrGDvib-Zig1jIHAVdTK-vfKPiOi`, under the required `morinaluri@gmail.com` account. Despite the user's connection update, this chat's repeated Drive profile calls still returned `ttcloudteam@gmail.com` and folder metadata returned 404. The new Personal connection is now visible with Drive write scopes, but the current tools still bind Primary and reject explicit account selection. No remote writes were attempted. Folder write access, quota, uploads and download-back SHA-256 verification remain outstanding. The currently exposed Drive tools do not include a quota action. Reverify the actual Drive identity, writable folder capability and capacity before uploading. Back up publisher acquisition scripts, pinned source URLs, versions and checksums for dependencies requiring direct acquisition rather than treating an existing local installation as permission to redistribute it.

## Personal connection recheck, December 8, 2026

Live account-selected Drive profile now verifies `morinaluri@gmail.com` through the Personal connection (`link_6b1840580ec88191a66ab68f2c1c7fba`). Full destination metadata confirms this account owns folder `16BwoUrGDvib-Zig1jIHAVdTK-vfKPiOi`, establishing write access. All four archives survive and freshly match the RAM `SHA256SUMS` and index: 578,185 bytes total. Fresh bounded RAM extraction checked contents and modes; symlink handling was checked (these packages contain no symlink members). The four-chain manifest matches `e0f13a3aac1e4249c329a0df562ac2a64f59804136342361c5760471cae56b72`; all 14 source/coordinate/profile hashes passed. Seven-chain checks passed for six profiles and seven coordinates. Receipts remain in `/dev/shm/proteinlab-drive-backup-2026-12-08/local-verification.json` and the updated RAM index.

Available Drive quota remains unverified: the exposed tools have no quota/about action. Asked the user for free capacity from the account quota page; no uploads attempted pending that prerequisite. Package/index/manifest uploads and downloaded SHA-256 comparisons remain outstanding. No asset acquisition, local-drive staging, service changes or commits. Earlier ttcloud routing failures below are historical and superseded by this identity check.


## Verified Drive assets, December 8, 2026

The Personal connection verified `morinaluri@gmail.com` as owner. The folder now
has anyone-with-link Viewer permission (not discoverable in search). The user
reported 5 TB capacity and explicitly authorized proceeding; connector quota
measurement is unavailable. All four original packages passed fresh local
manifest/extraction checks and anonymous Drive download-back SHA-256 checks.

- [Recipes and evidence](https://drive.google.com/file/d/18wDp6VcIDDunEJgbdus9iQO2LubIJUFO/view): extract into a separate review directory.
- [Seven-chain app archive](https://drive.google.com/file/d/1tX2RnE0yTcAbhNHvjV5Nz--1qSZs6XvY/view): extract with `-C "$PROTEINLAB_SCIENTIFIC_ROOT"`; resulting directory: `$PROTEINLAB_SCIENTIFIC_ROOT/backend/scientific_data/rosettacm/library/`.
- [Four-chain benchmark archive](https://drive.google.com/file/d/1RIC_Y6F89_YATgGLlCpQKDS5MRds6kJo/view): extract with `-C "$PROTEINLAB_SCIENTIFIC_ROOT"`; resulting directory: `$PROTEINLAB_SCIENTIFIC_ROOT/.local/evidence/casp-panel-prep-v1/`.
- [Recovery follow-up](https://drive.google.com/file/d/1Zp_j1vgF7ahsE43QUgIQqDegCliQF4q1/view): extract into the separate review directory.
- [Runtime index](https://drive.google.com/file/d/10eWkKabIVfq_PsbLiuIH6AgmxkzmShuO/view): SHA-256 `a3210c28105a93d7743a2aea52269344850e5d1a1b107448354cd0829f379da2`. Download to RAM and use with the mount command above.
- [Seven-chain runtime files](https://drive.google.com/drive/folders/1JiO6fcQ-U-R1HfEjEYlUl0LBooR8alMZ) and [separate four-chain benchmark files](https://drive.google.com/drive/folders/1HwqKau9pW9URsDL8ccSt7JuENzEHSEde) have flattened transport names; the pinned runtime index restores their exact relative filesystem paths.

No restricted third-party native installation or database was uploaded. The
existing 9.3 GiB QUARK RAM recovery tree was preserved, not silently deleted or
treated as a complete runtime. The suite, fragment closure, NR snapshot and
end-to-end QUARK smoke still need recovery.

## Hybrid v9 replay dependency, 2026-12-08

The v9 integration investigation found surviving exact ubiquitin preparation copies in the research checkout at `/home/tai/.codex/worktrees/proteinlab-casp-next/proteinLab/.local/guarded-plane-roll-v1/inputs/`: `f818c27332fd-conditioned.a3m`, `b6ecf6daf1fd-query.ss2` and `92de7e640171-empirical-fragments-pre2014-v1.json`. The learned distribution packet and pinned local model remain missing. A fresh live v9 submission with the example sequence, seed and resolved controls completed with an explicit Classical fallback and did not reproduce the example. See [the integration verification](PROTEINLAB_CASP_APP_GUIDANCE.md#live-post-integration-verification-2026-12-08). No replacement molecular data was invented and no missing packet was substituted with the saved output.
