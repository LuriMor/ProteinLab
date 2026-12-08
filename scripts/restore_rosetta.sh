#!/usr/bin/env bash
# Restore the pinned native engines into an existing Linux scientific root.
set -euo pipefail

: "${PROTEINLAB_SCIENTIFIC_ROOT:?Set this to an existing healthy Linux storage directory}"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python="$repo/.venv/bin/python"
root=$(realpath -e -- "$PROTEINLAB_SCIENTIFIC_ROOT")
sources=${1:-"$root/.local/rosetta-restore-sources"}
rosetta="$root/backend/engines/rosetta/install"
cm="$root/backend/engines/rosettacm/install"

"$python" - "$sources" "$rosetta" "$cm" <<'PY'
from pathlib import Path
from shutil import disk_usage
from sys import argv

from proteinlab.engine.scientific_storage import SCIENTIFIC_MOUNT, require_scientific_storage

sources, rosetta, cm = map(Path, argv[1:])
require_scientific_storage(rosetta, cm)
if not sources.is_dir():
    require_scientific_storage(sources)
if disk_usage(SCIENTIFIC_MOUNT).free < 7 * 1024**3:
    raise SystemExit("Rosetta restore needs at least 7 GiB free on the scientific volume")
if any(path.exists() or path.is_symlink() for path in (rosetta, cm)):
    raise SystemExit("Choose a fresh scientific root or verify the existing native installs")
PY

mkdir -p -- "$sources"
stage=$(mktemp -d "$root/.rosetta-restore.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
manifest=588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064
layer=d7bdf273f2aa08ed96b82b90ef632b432ed8f61acd82d43e1a7329860ee19c27
psipred=aba0c2a0caf88174c59959ee3fd0466da235eec9

acquire() {
    local url=$1 file=$2 digest=$3
    shift 3
    if [[ ! -f "$file" ]]; then
        "$python" -c 'from pathlib import Path; from sys import argv; from proteinlab.engine.scientific_storage import require_scientific_storage; require_scientific_storage(Path(argv[1]))' "$file.part"
        curl --fail --silent --show-error --location --retry 2 --output "$file.part" "$@" "$url"
        sha256sum --check <<< "$digest  $file.part"
        mv -T --no-clobber -- "$file.part" "$file"
    fi
    sha256sum --check <<< "$digest  $file"
}

registry=https://registry-1.docker.io/v2/rosettacommons/rosetta
auth=()
if [[ ! -f "$sources/manifest.json" || ! -f "$sources/rosetta-layer.tgz" ]]; then
    token=$(curl -fsS 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:rosettacommons/rosetta:pull' |
        "$python" -c 'import json, sys; print(json.load(sys.stdin)["token"])')
    auth=(-H "Authorization: Bearer $token")
fi
acquire "$registry/manifests/sha256:$manifest" "$sources/manifest.json" "$manifest" "${auth[@]}" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json'
acquire "$registry/blobs/sha256:$layer" "$sources/rosetta-layer.tgz" "$layer" "${auth[@]}"
acquire https://raw.githubusercontent.com/RosettaCommons/tools/main/fragment_tools/vall.jul19.2011.gz \
    "$sources/vall.jul19.2011.gz" ed2ccbfae074fe5c7a5b2d401cf836495d14b3ca40085a30e6418e0eb6cc2712
acquire "https://codeload.github.com/psipred/psipred/tar.gz/$psipred" \
    "$sources/psipred.tar.gz" b7e4d0adeb65b677161b94f4e027244917ee0a6f2ab441e364d59068b1b00dc9
acquire https://github.com/soedinglab/hh-suite/releases/download/v3.3.0/hhsuite-3.3.0-AVX2-Linux.tar.gz \
    "$sources/hhsuite.tgz" dade5d207820e3c96ddd29b6cbd3b3d525326315a8733c7ae27154bde2dbb065

mkdir -p "$stage/rosetta/"{bin,psipred} "$stage/rosettacm/"{bin,hhsuite} "$stage/psipred"
datadir=usr/local/lib/python3.8/dist-packages/pyrosetta/database
tar -xzf "$sources/rosetta-layer.tgz" -C "$stage" --wildcards 'usr/local/bin/*' "$datadir/*"
mv -- "$stage/$datadir" "$stage/rosetta/database"
mv -- "$stage"/usr/local/bin/{lib*.so,AbinitioRelax*,fragment_picker*} "$stage/rosetta/bin/"
mv -- "$stage"/usr/local/bin/{partial_thread*,rosetta_scripts*} "$stage/rosettacm/bin/"
for lib in "$stage"/rosetta/bin/lib*.so; do
    ln -s "../../../rosetta/install/bin/${lib##*/}" "$stage/rosettacm/bin/"
done
cp -- "$sources/manifest.json" "$stage/rosetta/rosetta-image-manifest.json"
cp -- "$sources/vall.jul19.2011.gz" "$stage/rosetta/"
tar -xzf "$sources/psipred.tar.gz" -C "$stage/psipred" --strip-components=1
make -C "$stage/psipred/src"
make -C "$stage/psipred/src" install
cp -a -- "$stage"/psipred/{bin,data,LICENSE} "$stage/rosetta/psipred/"
tar -xzf "$sources/hhsuite.tgz" -C "$stage/rosettacm/hhsuite"

mkdir -p -- "$(dirname -- "$rosetta")" "$(dirname -- "$cm")"
mv -T --no-clobber -- "$stage/rosetta" "$rosetta"
mv -T --no-clobber -- "$stage/rosettacm" "$cm"
"$python" -c 'from proteinlab.engine import rosetta_native as engine; engine._require_installation(engine._root())'
