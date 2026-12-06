"""Original local QUARK QE using the official 2021 native release.

The package's unused DeepMSA/contact-prediction jobs are omitted. Genuine local
PSI-BLAST profiles, both original secondary predictors, fragment selection,
MODE=1 REMC, SPICKER and ModRefiner retain their supplied implementations.
"""

import bz2
import json
import os
import re
import shlex
import shutil
import signal
from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from subprocess import DEVNULL, STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING

from pydantic import Field

from proteinlab.engine.contracts import (
    Contract,
    ExecutionBudget,
    ExecutionContext,
    Metric,
    Representation,
    RunProgress,
    RunSnapshot,
    ScientificVersions,
    SolverResult,
)
from proteinlab.engine.native_output import NativePrediction, native_result, read_native_backbone
from proteinlab.engine.scientific_storage import native_scratch, require_scientific_storage

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

VERSION = "quark-qe-2021-v1"
SCHEMA_VERSION = "quark-qe-v1"
POLICY_VERSION = "quark-qe-2021-primary-model-v1"
PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = PROJECT / "backend/engines/quark/install/C-QUARK-1.0"
DEFAULT_DATA = PROJECT / "backend/scientific_data/quark"
SCIENCE = ScientificVersions(
    chemistry="quark-2021-original-reduced",
    geometry="quark-2021-native-qe-modrefiner",
    score="quark-2021-native-mode1",
    datasets={
        "quark_suite": "sha256:4a1245c7bdbd1854475f3908d697e9ab54e76dc7c147fc5c3e0dcde8407711ac",
        "nr": "sha256:29d9f82c5c12a48aa1626ef2c16f305bd47c75a3973954dbcc2b45407d9fe56d",
        "nr_alias": "nr-2013-02-28-sha256:3a81988c4baff7ace29c5849d851c5fe758dc1631d9c1587f1bbc01e2c083f4d",
        "fragment_list": "sha256:dd213849c9f820ae7e4ed83ee6f4708416d905ff2a8582659c3547d03fe72290",
        "fragment_profiles": "sha256:a58ea3e5bcd722936fb4d2cf1506cb838f9c3fbf85a18431e833cf3fca26eafa",
        "fragment_features": "sha256:77b6c6bec5d8f16380fb32ae25f29bb467706c31b8ba782d12ec7674974f465f",
    },
)
CORE_SHA256 = "ca62c34d47ab7944017d23c76c8e78dbe1bfc7f9e3a48d18f1215413122f4d20"
ASSET_MANIFEST_SHA256 = "1e5ddd6bf4f40aef675633aaabdefeb9d633ae7da7f9f9324f98bd3ab2a6b1fe"
NR_SHA256 = "29d9f82c5c12a48aa1626ef2c16f305bd47c75a3973954dbcc2b45407d9fe56d"
NR_ALIAS_SHA256 = "3a81988c4baff7ace29c5849d851c5fe758dc1631d9c1587f1bbc01e2c083f4d"
ABS_URL = "https://aideepmed.com/C-QUARK/download/abs.zip"
FRAGMENT_MEMBERS = {
    "abs/biglib/new_cullpdb": (466515, SCIENCE.datasets["fragment_list"][7:]),
    "abs/biglib/allinfomtx.lib": (3252771952, SCIENCE.datasets["fragment_profiles"][7:]),
    "abs/biglib/allfeat.lib": (1102634560, SCIENCE.datasets["fragment_features"][7:]),
}
EXECUTABLES = (
    "blast/bin/blastpgp",
    "blast/bin/makemat",
    "QUARKmod/QUARK_REMC",
    "QUARKmod/spicker50",
    "abs/psipred/psipred",
    "abs/psipred/psipass2",
    "abs/mybin/getannfeature",
    "abs/mybin/simple_onetestsas",
    "abs/mybin/simple_onetestphi",
    "abs/mybin/simple_onetestpsi",
    "abs/mybin/mkturn",
    "abs/mybin/simple_turn",
    "abs/mybin/mkfragments6",
    "abs/mybin/calctopdh2",
    "abs/mybin/mcrefinement",
    "abs/mybin/emrefinement",
    "abs/mybin/solve",
)
PREPARED_FILES = (
    "psitmp.chk",
    "blast.out",
    "pssm.txt",
    "mtx",
    "seq.dat",
    "seq.ss",
    "protein.ss2",
    "protein.horiz",
    "seq.dat.ss",
    "sol.txt",
    "phi.txt",
    "psi.txt",
    "turn.txt",
    "topdh.topdh",
    "rmsinp",
)


class QuarkParameters(Contract):
    independent_runs: int = Field(default=5, strict=True, ge=1, le=10, title="Independent runs")
    remc_cycles: int = Field(default=500, strict=True, ge=1, le=500, title="REMC cycles")


def _paths() -> tuple[Path, Path, Path]:
    default_nr = DEFAULT_DATA / "nr/nr"
    ready = DEFAULT_DATA / "ready.json"
    if ready.is_file():
        try:
            default_nr = Path(json.loads(ready.read_text())["nr"]["prefix"])
        except (ValueError, KeyError, TypeError):
            pass
    return (
        Path(os.environ.get("PROTEINLAB_QUARK_ROOT", str(DEFAULT_ROOT))).resolve(),
        Path(os.environ.get("PROTEINLAB_QUARK_LIBRARY", str(DEFAULT_DATA / "abs"))).resolve(),
        Path(os.environ.get("PROTEINLAB_QUARK_NR", str(default_nr))).resolve(),
    )


@lru_cache(maxsize=2048)
def _digest(path: Path, stamp: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _sha256(path: Path) -> str:
    info = path.stat()
    return _digest(
        path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    )


def _require_fragment_library(provenance: object, library: Path) -> None:
    """Bind the final provisioning receipt to the pinned original fragment closure.

    Provisioning verifies full member CRC32 and SHA256 before writing its marker.
    Catalogue checks validate that receipt and expanded file sizes, without reading
    4.36 GB on each fresh server process.
    """
    if not isinstance(provenance, dict) or (
        provenance.get("source") != ABS_URL
        or provenance.get("complete_required_qe_dataset") is not True
        or not isinstance(provenance.get("path"), str)
        or Path(provenance.get("path", "")).resolve() != library
    ):
        raise ValueError("QUARK requires its verified original fragment-library receipt")
    members = provenance.get("members")
    if not isinstance(members, list) or len(members) != len(FRAGMENT_MEMBERS):
        raise ValueError("QUARK fragment-library receipt has an incomplete member list")
    recorded = {item.get("name"): item for item in members if isinstance(item, dict)}
    if recorded.keys() != FRAGMENT_MEMBERS.keys():
        raise ValueError("QUARK fragment-library receipt names differ from the original closure")
    for name, (size, checksum) in FRAGMENT_MEMBERS.items():
        item = recorded[name]
        if item.get("expanded_bytes") != size or item.get("sha256") != checksum:
            raise ValueError(f"QUARK fragment provenance differs from pinned member {name}")
        path = library / name.removeprefix("abs/")
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"QUARK original fragment member missing or truncated: {path}")


def _require_installation(
    root: Path, library: Path, nr: Path, *, verify_assets: bool = True
) -> None:
    # Read this small final-only marker before hashing any installed assets. Never
    # rehash the multi-gigabyte NR/fragment archives on catalogue reads.
    ready = nr.parent.parent / "ready.json"
    if not ready.is_file():
        raise FileNotFoundError(f"QUARK scientific data verification is incomplete: {ready}")
    manifest = json.loads(ready.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("complete") is not True:
        raise ValueError("QUARK scientific data has not passed complete verification")
    nr_provenance = manifest.get("nr")
    if not isinstance(nr_provenance, dict) or (
        nr_provenance.get("publisher_snapshot") is not True
        or nr_provenance.get("archive_sha256") != NR_SHA256
        or nr_provenance.get("source") != "https://seq2fun.dcmb.med.umich.edu/library/nr.tar.gz"
        or not isinstance(nr_provenance.get("prefix"), str)
        or Path(nr_provenance.get("prefix", "")).resolve() != nr
    ):
        raise ValueError("QUARK requires the verified original publisher NR distribution")
    for item in EXECUTABLES:
        path = root / item
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"QUARK native installation is missing executable {path}")
    if _sha256(root / "QUARKmod/QUARK_REMC") != CORE_SHA256:
        raise ValueError(
            "The original QUARK_REMC executable checksum differs from the pinned release"
        )
    asset_manifest = root / "asset-manifest.json"
    if _sha256(asset_manifest) != ASSET_MANIFEST_SHA256:
        raise ValueError("QUARK original asset manifest differs from the verified release")
    if verify_assets:
        for name, expected in json.loads(asset_manifest.read_text(encoding="ascii")).items():
            if _sha256(root / name) != expected:
                raise ValueError(f"Original QUARK asset checksum differs: {name}")
    _require_fragment_library(manifest.get("abs"), library)
    alias = nr.with_suffix(".pal")
    volumes = []
    if alias.is_file():
        if _sha256(alias) != NR_ALIAS_SHA256:
            raise ValueError(
                "Original publisher NR alias differs from the pinned 2013-02-28 dataset"
            )
        for line in alias.read_text(encoding="ascii").splitlines():
            if line.startswith("DBLIST "):
                volumes.extend(shlex.split(line)[1:])
        if not volumes:
            raise ValueError("QUARK NR alias contains no database volumes")
    else:
        volumes = [nr.name]
    for volume in volumes:
        if Path(volume).name != volume:
            raise ValueError("QUARK NR alias must name local database volumes")
        for extension in ("pin", "phr", "psq"):
            path = nr.parent / f"{volume}.{extension}"
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"QUARK full NR database is missing {path}")
            if extension == "pin":
                with path.open("rb") as stream:
                    if int.from_bytes(stream.read(4), "big") != 4:
                        raise ValueError(f"QUARK legacy PSI-BLAST requires dbV4 indexes: {path}")


def _run(
    command: list[str],
    work: Path,
    output: str,
    context: ExecutionContext,
    *,
    environment: dict[str, str] | None = None,
) -> int:
    """Stop and reap an entire native pipeline, including Perl's child processes."""
    context.checkpoint()
    started = monotonic()
    with (
        (work / output).open("wb") as log,
        Popen(
            command,
            cwd=work,
            stdin=DEVNULL,
            stdout=log,
            stderr=STDOUT,
            start_new_session=True,
            env={**(os.environ if environment is None else environment), "TMPDIR": str(work)},
        ) as process,
    ):
        try:
            while True:
                context.checkpoint()
                try:
                    status = process.wait(timeout=0.2)
                    break
                except TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        if status:
            with (work / output).open("rb") as failure:
                failure.seek(max(0, (work / output).stat().st_size - 4096))
                tail = failure.read().decode(errors="replace").strip()
            raise RuntimeError(f"QUARK stage {output} exited with status {status}: {tail}")
    return round((monotonic() - started) * 1000)


def _require_outputs(work: Path, names: tuple[str, ...]) -> None:
    for name in names:
        path = work / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Original QUARK stage did not produce {name}")


def _search_concurrency(tasks: int) -> int:
    """A deployment ceiling changes scheduling only, never the native ensemble."""
    value = os.environ.get("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES")
    if value is None:
        return tasks
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError("PROTEINLAB_QUARK_MAX_CONCURRENT_SEARCHES must be a positive integer")
    return min(tasks, int(value))


def _run_independent_searches(scripts: list[Path], work: Path, context: ExecutionContext) -> None:
    """Schedule native independent runs in their original isolated scratch dirs.

    Only this coordinator thread invokes caller callbacks. A failed/cancelled
    batch kills and reaps every native wrapper's full process group.
    """
    concurrency = _search_concurrency(len(scripts))
    if not scripts:
        return
    queued = iter(scripts)
    processes: list[tuple[Popen, Path]] = []
    with ExitStack() as files:
        try:
            pending: list[tuple[Popen, Path]] = []
            exhausted = False
            while pending or not exhausted:
                context.checkpoint()
                while len(pending) < concurrency and not exhausted:
                    script = next(queued, None)
                    if script is None:
                        exhausted = True
                        break
                    context.checkpoint()
                    output = work / f"{script.stem}.log"
                    log = files.enter_context(output.open("wb"))
                    process = Popen(
                        ["perl", str(script)],
                        cwd=work,
                        stdin=DEVNULL,
                        stdout=log,
                        stderr=STDOUT,
                        start_new_session=True,
                        env={**os.environ, "TMPDIR": str(work)},
                    )
                    processes.append((process, output))
                    pending.append((process, output))
                remaining = []
                for process, output in pending:
                    try:
                        status = process.wait(timeout=0.2 / len(pending))
                    except TimeoutExpired:
                        remaining.append((process, output))
                        continue
                    if status:
                        with output.open("rb") as failure:
                            failure.seek(max(0, output.stat().st_size - 4096))
                            tail = failure.read().decode(errors="replace").strip()
                        raise RuntimeError(
                            f"QUARK stage {output.name} exited with status {status}: {tail}"
                        )
                pending = remaining
        finally:
            for process, _ in processes:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            for process, _ in processes:
                process.wait()


def _materialize(source: Path, destination: Path, values: dict[str, str | int | Path]) -> None:
    text = source.read_text(encoding="ascii")
    for name, value in values.items():
        text = text.replace(f"!{name}!", str(value))
    # Relocate only the supplied Perl wrappers' scratch paths. The original
    # files and their native executable invocations retain their installed bytes.
    private_root = destination.parent.parent
    text, changed = re.subn(
        r'(?m)^\$work_dir="/tmp/[^"\n]+/\$tag";',
        lambda _: f'$work_dir="{private_root}/$tag";',
        text,
    )
    if changed != 1:
        raise ValueError(f"Original QUARK scratch layout changed: {source.name}")
    if source.name == "mkinputmod":
        fragment = (source.parent / "makefragment.pl").read_text(encoding="ascii")
        fragment = fragment.replace('"/tmp/$usrname/$tag"', f'"{private_root}/$tag"')
        fragment_path = private_root / "makefragment.pl"
        fragment_path.write_text(fragment, encoding="ascii")
        text = text.replace("cat $bindir/makefragment.pl", f"cat {fragment_path}")
    active = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    unresolved = re.findall(r"![A-Z][A-Z0-9_]*!", active)
    if unresolved:
        raise ValueError(f"Unresolved original QUARK script parameters: {unresolved}")
    destination.write_text(text, encoding="ascii")


def _reuse_search_inputs(root: Path, work: Path, context: ExecutionContext) -> dict[str, str]:
    """Expand immutable inputs once per execution, preserving original bytes.

    The native wrapper copies these into each search's private scratch. Copies,
    rather than hard links, preserve isolation even if native code writes inputs.
    No profiles, donor selection or stochastic results are cached across runs.
    """
    context.checkpoint()
    template = (root / "QUARKmod/submitquarkmod").read_text(encoding="ascii")
    match = re.search(r"@ff2=qw\((.*?)\);", template, re.DOTALL)
    if match is None:
        raise ValueError("Original QUARK statistical input list changed")
    assets = match[1].split()
    if not assets or any(re.fullmatch(r"[A-Za-z0-9_.-]+", name) is None for name in assets):
        raise ValueError("Original QUARK statistical input names changed")
    directory = work.parent / "search-inputs"
    directory.mkdir()
    for source, name in (
        *((work / f"{length}seqfra.topse.bz2", f"{length}seqfra.topse") for length in range(1, 21)),
        *((root / "abs/mybin" / f"{name}.bz2", name) for name in assets),
    ):
        context.checkpoint()
        with bz2.open(source, "rb") as compressed, (directory / name).open("wb") as expanded:
            while block := compressed.read(1 << 20):
                context.checkpoint()
                expanded.write(block)
        _require_outputs(directory, (name,))
    replacements = {
        "`cp $inputdir/${i}seqfra.topse.bz2 ./${i}seqfra.topse.bz2`;\n"
        "\t`bunzip2 ${i}seqfra.topse.bz2`;": f"`cp {directory}/${{i}}seqfra.topse ./${{i}}seqfra.topse`;",
        "`cp $bindir2/$f.bz2 .`;\n\t`bunzip2 $f.bz2`;": f"`cp {directory}/$f .`;",
    }
    # Check the exact upstream boundaries before writing any modified driver.
    if any(template.count(old) != 1 for old in replacements):
        raise ValueError("Original QUARK input decompression layout changed")
    return replacements


def _validate_secondary(path: Path, sequence: str) -> None:
    rows = [line.split() for line in path.read_text().splitlines()]
    rows = [row for row in rows if len(row) == 6 and row[0].isdigit()]
    if len(rows) != len(sequence):
        raise RuntimeError(f"Original secondary predictor returned incomplete rows in {path.name}")
    for index, (row, amino_acid) in enumerate(zip(rows, sequence, strict=True), 1):
        probabilities = [float(value) for value in row[3:]]
        if (
            int(row[0]) != index
            or row[1] != amino_acid
            or row[2] not in {"C", "H", "E"}
            or not all(isfinite(value) and 0 <= value <= 1 for value in probabilities)
        ):
            raise RuntimeError(
                f"Original secondary predictor returned invalid probabilities in {path.name}"
            )


def _profiles(root: Path, nr: Path, work: Path, context: ExecutionContext) -> dict[str, int]:
    elapsed = {}
    environment = {**os.environ, "BLASTMAT": str(root / "blast/data")}
    elapsed["profile_elapsed"] = _run(
        [
            str(root / "blast/bin/blastpgp"),
            "-b",
            "1000",
            "-j",
            "3",
            "-h",
            "0.001",
            "-d",
            str(nr),
            "-i",
            "seq.fasta",
            "-C",
            "psitmp.chk",
            "-Q",
            "pssm.txt",
        ],
        work,
        "blast.out",
        context,
        environment=environment,
    )
    _require_outputs(work, ("psitmp.chk", "pssm.txt", "blast.out"))
    shutil.copyfile(work / "seq.fasta", work / "psitmp.fasta")
    (work / "psitmp.sn").write_text("psitmp.fasta\n", encoding="ascii")
    (work / "psitmp.pn").write_text("psitmp.chk\n", encoding="ascii")
    elapsed["matrix_elapsed"] = _run(
        [str(root / "blast/bin/makemat"), "-P", "psitmp"],
        work,
        "makemat.log",
        context,
        environment=environment,
    )
    _require_outputs(work, ("psitmp.mtx",))
    shutil.copyfile(work / "psitmp.mtx", work / "mtx")
    # The original predictor reuses the real profile files in the current directory.
    # Its library argument must retain the package's expected nr/nr layout.
    libview = work.parent / "library"
    (libview / "nr").mkdir(parents=True)
    for path in nr.parent.iterdir():
        if path.is_file():
            (libview / "nr" / path.name).symlink_to(path)
    elapsed["secondary_structure_elapsed"] = _run(
        ["perl", str(root / "PSSpred/mPSSpred.pl"), "seq.fasta", str(root), str(libview)],
        work,
        "PSSpred.log",
        context,
    )
    _require_outputs(work, ("seq.dat", "seq.dat.ss", *(f"output{i}.ss" for i in range(1, 8))))
    sequence = "".join(
        line for line in (work / "seq.fasta").read_text().splitlines() if not line.startswith(">")
    )
    _validate_secondary(work / "seq.dat.ss", sequence)
    # This reproduces runQUARK.pl: PSSpred seq.dat is retained, its probability
    # output is archived as seq.ss; mkinputmod generates PSIPRED seq.dat.ss.
    (work / "seq.dat.ss").rename(work / "seq.ss")
    return elapsed


def _prepare(
    root: Path,
    library: Path,
    nr: Path,
    work: Path,
    context: ExecutionContext,
    *,
    benchmark: bool = False,
    excluded_donors: frozenset[str] = frozenset(),
    validate_fragments: bool = True,
) -> dict[str, int]:
    elapsed = _profiles(root, nr, work, context)
    _materialize(
        root / "QUARKmod/mkinputmod",
        work / "prepare.pl",
        {
            "S": "query",
            "TAG": "prepare",
            "RUN": "benchmark" if benchmark else "real",
            "DATADIR": work,
            "USER": work.parent.name,
            "BINDIR": root / "QUARKmod",
            "BINQDIR": root / "abs/mybin",
            "QDBDIR": library,
            "BLASTBINDIR": root / "blast/bin",
            "NR": nr,
            "PSIPREDDIR": root / "abs/psipred",
        },
    )
    if benchmark:
        script = work / "prepare.pl"
        source = script.read_text(encoding="ascii")
        marker = "###########fragment generations\n"
        if source.count(marker) != 1:
            raise ValueError("Original QUARK fragment-selection boundary changed")
        donors = " ".join(sorted(excluded_donors))
        guard = (
            'open(my $excluded, "<", "$datadir/bhomolisti.txt") '
            'or die "Native QUARK homology list is missing: $!";\n'
            "my %excluded_chain;\n"
            "while (my $line = <$excluded>) {\n"
            '    my (undef, undef, $chain) = split " ", $line;\n'
            "    $excluded_chain{$chain} = 1 if defined $chain;\n"
            "}\n"
            "close($excluded);\n"
            f"for my $chain (qw({donors})) {{\n"
            '    die "Compiled QUARK donor $chain was not excluded by native alignment"\n'
            "        unless exists $excluded_chain{$chain};\n"
            "}\n\n"
        )
        script.write_text(source.replace(marker, guard + marker), encoding="ascii")
    elapsed["fragment_picking_elapsed"] = _run(
        ["perl", str(work / "prepare.pl")], work, "fragment_preparation.log", context
    )
    _require_outputs(work, PREPARED_FILES)
    sequence = "".join(
        line for line in (work / "seq.fasta").read_text().splitlines() if not line.startswith(">")
    )
    _validate_secondary(work / "protein.ss2", sequence)
    for length in range(1, 21):
        file = work / f"{length}seqfra.topse.bz2"
        _require_outputs(work, (file.name,))
        if not validate_fragments:
            # The caller must immediately validate through full shared expansion
            # before launching native searches. Direct callers retain validation.
            continue
        # Decode the complete stream now so truncated fragments fail before native search.
        with bz2.open(file, "rb") as stream:
            while stream.read(1 << 20):
                context.checkpoint()
    return elapsed


def _search(
    root: Path,
    work: Path,
    parameters: QuarkParameters,
    seed: int,
    context: ExecutionContext,
    *,
    input_replacements: dict[str, str] | None = None,
) -> int:
    started = monotonic()
    # Fail invalid deployment configuration before any native search preparation.
    _search_concurrency(parameters.independent_runs)
    replacements = input_replacements
    if replacements is None:
        replacements = (
            _reuse_search_inputs(root, work, context) if parameters.independent_runs > 1 else {}
        )
    scripts = []
    for index in range(1, parameters.independent_runs + 1):
        script = work / f"search{index}.pl"
        _materialize(
            root / "QUARKmod/submitquarkmod",
            script,
            {
                "S": "query",
                "REST": "",
                "RESTIT": "",
                "PIPE": "QE",
                "MC": "REMC",
                "TAG": f"search{index}",
                "TYPE": "hard",
                "I": index,
                "NCYCLE": parameters.remc_cycles,
                "HOUR": 50,
                "INITDAT": "init.dat",
                "BINDIR": root / "QUARKmod",
                "BINQDIR": root / "abs/mybin",
                "DATADIR": work,
                "USER": work.parent.name,
                "COMMDIR": root / "common",
                "NDECOY": 50,
                "NANN": 350,
            },
        )
        # This supplied driver parameter is normally I+101. Resolve the recorded
        # request seed into the native signed-integer range without changing moves/scores.
        text = script.read_text(encoding="ascii")
        if "$random=$I+101;" not in text:
            raise ValueError("Original QUARK seed parameter layout changed")
        text = text.replace("$random=$I+101;", f"$random={(seed + index - 1) % (2**31 - 1) + 1};")
        for original, replacement in replacements.items():
            if text.count(original) != 1:
                raise ValueError("Original QUARK input decompression layout changed")
            text = text.replace(original, replacement)
        script.write_text(text, encoding="ascii")
        scripts.append(script)
    # At most ten native processes (the upstream independent-run range). Each
    # reads prepared inputs and writes uniquely indexed outputs in its own dir.
    _run_independent_searches(scripts, work, context)
    for index in range(1, parameters.independent_runs + 1):
        _require_outputs(work, (f"rep30.tra{index}E.bz2", f"out{index}E.d"))
    return round((monotonic() - started) * 1000)


def _cluster_refine(root: Path, work: Path, context: ExecutionContext) -> tuple[int, int]:
    trajectories = sorted(work.glob("rep*.tra*E.bz2"))
    if len(trajectories) < 2:
        raise RuntimeError("QUARK did not produce sufficient original trajectories for SPICKER")
    names = []
    for path in trajectories:
        name = path.name.removesuffix(".bz2")
        with bz2.open(path, "rb") as source, (work / name).open("wb") as destination:
            while block := source.read(1 << 20):
                context.checkpoint()
                destination.write(block)
        names.append(name)
    (work / "tra.in").write_text(f"{len(names)} 1 1\n" + "\n".join(names) + "\n", encoding="ascii")
    elapsed = _run([str(root / "QUARKmod/spicker50")], work, "spicker.log", context)
    _require_outputs(work, ("closc1.pdb", "combo1.pdb", "rst.dat", "str.txt"))
    match = re.search(r"Number of clusters:\s*(\d+)", (work / "rst.dat").read_text())
    if match is None or int(match[1]) < 1:
        raise RuntimeError("Original SPICKER did not report a positive cluster count")
    # The documented -nmodel 1 profile preserves the original primary cluster
    # selection and produces the single result supported by ProteinLab.
    models = 1
    for rank in range(1, models + 1):
        _require_outputs(work, (f"closc{rank}.pdb", f"combo{rank}.pdb"))
        elapsed += _run(
            [
                "perl",
                str(root / "QUARKmod/EMrefinement.pl"),
                str(work),
                str(root / "abs/mybin"),
                f"closc{rank}.pdb",
                f"combo{rank}.pdb",
            ],
            work,
            f"refinement{rank}.log",
            context,
        )
        _require_outputs(work, (f"hemmcclosc{rank}.pdb",))
    return elapsed, models


def _predict(
    snapshot: RunSnapshot,
    context: ExecutionContext,
    root: Path,
    library: Path,
    nr: Path,
    work: Path,
    *,
    benchmark: bool = False,
    excluded_donors: frozenset[str] = frozenset(),
) -> NativePrediction:
    parameters = QuarkParameters.model_validate(snapshot.parameters)
    _search_concurrency(parameters.independent_runs)
    if excluded_donors and (
        not benchmark
        or any(re.fullmatch(r"[A-Za-z0-9_]{5}", donor) is None for donor in excluded_donors)
    ):
        raise ValueError("QUARK donor checks require benchmark mode and compiled chain identifiers")
    if not work.is_dir() or any(work.iterdir()):
        raise ValueError("QUARK requires an existing empty private work directory")
    # Original scripts interpolate paths in Perl/shell, so reject unsafe paths.
    if any(re.search(r"[^A-Za-z0-9_./-]", str(path)) for path in (root, library, nr, work)):
        raise ValueError(
            "QUARK paths must contain only letters, digits, underscores, hyphens, dots or slashes"
        )
    (work / "seq.fasta").write_text(f">query\n{snapshot.sequence}\n", encoding="ascii")
    shutil.copyfile(work / "seq.fasta", work / "seq.txt")
    started = monotonic()
    context.publish(
        RunProgress(
            stage="quark_profiles", stage_version=VERSION, step=0, evaluations=0, elapsed_ms=0
        )
    )
    if benchmark:
        manifest = json.loads((nr.parent.parent / "ready.json").read_text())
        if manifest.get("abs", {}).get("benchmark_complete") is not True:
            raise FileNotFoundError(
                "QUARK benchmark requires its complete verified biglib/SEQ library"
            )
        for name in ("align", "calchomoi2"):
            if not os.access(root / f"abs/mybin/{name}", os.X_OK):
                raise FileNotFoundError(f"QUARK benchmark requires original {name}")
    elapsed = _prepare(
        root,
        library,
        nr,
        work,
        context,
        benchmark=benchmark,
        excluded_donors=excluded_donors,
        validate_fragments=parameters.independent_runs == 1,
    )
    replacements = None
    if parameters.independent_runs > 1:
        expansion_started = monotonic()
        replacements = _reuse_search_inputs(root, work, context)
        elapsed["search_input_expansion_elapsed"] = round((monotonic() - expansion_started) * 1000)
    context.publish(
        RunProgress(
            stage="quark_remc",
            stage_version=VERSION,
            step=1,
            evaluations=0,
            elapsed_ms=round((monotonic() - started) * 1000),
        )
    )
    elapsed["fold_elapsed"] = _search(
        root, work, parameters, snapshot.seed, context, input_replacements=replacements
    )
    context.publish(
        RunProgress(
            stage="quark_refinement",
            stage_version=VERSION,
            step=2,
            evaluations=0,
            elapsed_ms=round((monotonic() - started) * 1000),
        )
    )
    elapsed["clustering_refinement_elapsed"], models = _cluster_refine(root, work, context)
    pdb = (work / "hemmcclosc1.pdb").read_bytes()
    read_native_backbone(pdb, snapshot.sequence)
    metrics = {
        name: Metric(method="quark_qe", method_version=VERSION, units="ms", value=value)
        for name, value in elapsed.items()
    }
    metrics["independent_runs"] = Metric(
        method="quark_qe", method_version=VERSION, units="count", value=parameters.independent_runs
    )
    metrics["concurrent_search_limit"] = Metric(
        method="quark_qe",
        method_version=VERSION,
        units="count",
        value=_search_concurrency(parameters.independent_runs),
    )
    metrics["refined_models"] = Metric(
        method="quark_qe",
        method_version=VERSION,
        units="count",
        value=models,
    )
    metrics["fragment_homology_policy"] = Metric(
        method="quark_qe",
        method_version=VERSION,
        units="policy",
        value="original-benchmark-identity-cutoff-0.30"
        if benchmark
        else "original-real-all-donors",
    )
    return NativePrediction(pdb=pdb, metrics=metrics)


def predict(snapshot: RunSnapshot, context: ExecutionContext) -> NativePrediction:
    root, library, nr = _paths()
    require_scientific_storage(root, library, nr)
    _require_installation(root, library, nr)
    with TemporaryDirectory(prefix="proteinlab-quark-", dir=native_scratch()) as temporary:
        work = Path(temporary) / "data"
        work.mkdir()
        return _predict(snapshot, context, root, library, nr, work)


def _execute(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    return native_result(snapshot, predict(snapshot, context))


def quark_solver() -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    return InstalledSolver(
        algorithm_id="quark",
        implementation_version=VERSION,
        parameter_schema_version=SCHEMA_VERSION,
        default_policy_version=POLICY_VERSION,
        science=SCIENCE,
        parameter_model=QuarkParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=1, max_wall_ms=86_400_000),
        max_budget=ExecutionBudget(max_evaluations=1, max_wall_ms=604_800_000),
        # The supplied fixed 1..20 picker aborts with std::bad_alloc when a
        # requested fragment is longer than a short query by two or more sites.
        # Preserve that original workflow rather than inventing padded fragments.
        min_sequence_length=20,
        max_sequence_length=50,
        execute=_execute,
    )


def installed_quark() -> "InstalledSolver | None":
    try:
        paths = _paths()
        require_scientific_storage(*paths)
        _require_installation(*paths, verify_assets=False)
    except (OSError, ValueError):
        return None
    return quark_solver()
