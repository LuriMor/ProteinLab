"""Local Rosetta 3.15 fragment assembly and FastRelax."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from itertools import islice, pairwise
from math import isfinite
from os import R_OK, X_OK, access, environ
from pathlib import Path
from subprocess import DEVNULL, STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING

from pydantic import Field, JsonValue

from proteinlab.engine.contracts import (
    Contract,
    ExecutionBudget,
    ExecutionContext,
    Metric,
    Objective,
    Representation,
    RunProgress,
    RunSnapshot,
    ScientificVersions,
    SolverResult,
)
from proteinlab.engine.native_execution import native_worker_count, run_native_tasks
from proteinlab.engine.native_output import NativePrediction, native_result
from proteinlab.engine.native_prep_cache import _digest as _verified_digest
from proteinlab.engine.native_prep_cache import cached_preparation, fingerprint, tree_fingerprint
from proteinlab.engine.scientific_storage import native_scratch, require_scientific_storage

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

ROSETTA_VERSION = "rosetta-3.15-abrelax-v2"
ROSETTA_PARALLEL_VERSION = "rosetta-3.15-abrelax-v3"
SCHEMA_VERSION = "rosetta-abrelax-v1"
POLICY_VERSION = "rosetta-single-sequence-v2"
SCIENCE = ScientificVersions(
    chemistry="rosetta-3.15-fa_standard",
    geometry="rosetta-3.15-classicabinitio-fastrelax",
    score="rosetta-3.15-centroid-ref2015",
    datasets={
        "rosetta_image": "sha256:588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064",
        "vall": "2011-07-19-git:c0a8ba9630dce4fd5625817dde76f126b38fe9d1",
        "psipred": "4.1-git:aba0c2a0caf88174c59959ee3fd0466da235eec9",
        "fragment_picker_profile": "rosetta-best-fragments-demo-predA-v1",
    },
)
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "backend/engines/rosetta/install"
FRAGMENTS_PER_POSITION = 200
FOLD_INPUTS = (
    "query.fasta",
    f"query.{FRAGMENTS_PER_POSITION}.3mers",
    f"query.{FRAGMENTS_PER_POSITION}.9mers",
)
ABINITIO_9MER_DEPTH = 25
_PICKER_POSITION = re.compile(rb"(position: +(\d+) neighbors:)( +\d+)\n")
PINNED_SHA256 = {
    "rosetta-image-manifest.json": "588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064",
    "bin/AbinitioRelax": "0801a24766dbe1f93cef99e0af83cfe855c381f70c8224316c39b202fffceae2",
    "bin/fragment_picker": "d20f249553763ad7e384c377a7a761991dbcb934a9be50f9d43a00e2571a93b8",
    "bin/libprotocols_b.6.so": "520d79a5d5b5ecae82990f85beef1d51d2c5189428ae16aff76306de275e3561",
    "bin/libprotocols.4.so": "d18f154aa7dbbe9a3759cfd148abbbdca0b3fa5a05e964f15a0bf65b44ef4295",
    "database/scoring/weights/ref2015.wts": "51eab37a72af35d95b05a942e6dc4cfd34ed5744c3f8be149e4fe5609ebe0654",
    "vall.jul19.2011.gz": "ed2ccbfae074fe5c7a5b2d401cf836495d14b3ca40085a30e6418e0eb6cc2712",
    "psipred/data/weights.dat": "bc52590337c568b84ce8c94efac16f6180322631aac4f6f500a523df7cf0d994",
    "psipred/data/weights.dat2": "be6899f5ab7e9d27c594b65d811820cea536c800bea19af442d815381c2481c4",
    "psipred/data/weights.dat3": "5f7e3902270a9d3376109bf4849fa9e69a844e3f80059bbe591c4c3f857af1f8",
    "psipred/data/weights_p2.dat": "93aaa06acaf6f3f64862416569b53c77f0bf2c125a8c1ceabd359359909ea4c9",
}


class RosettaParameters(Contract):
    decoy_count: int = Field(default=10, strict=True, ge=1, le=100, title="Decoys")
    cycle_multiplier: int = Field(
        default=10, strict=True, ge=1, le=10, title="Rosetta cycle multiplier"
    )


def _root() -> Path:
    return Path(environ.get("PROTEINLAB_ROSETTA_ROOT", str(DEFAULT_ROOT))).resolve()


def _require_installation(root: Path) -> None:
    executables = (
        "bin/AbinitioRelax",
        "bin/fragment_picker",
        "psipred/bin/seq2mtx",
        "psipred/bin/psipred",
        "psipred/bin/psipass2",
    )
    for name in {*executables, *PINNED_SHA256}:
        path = root / name
        if not path.is_file() or not access(path, X_OK if name in executables else R_OK):
            raise FileNotFoundError(f"Rosetta 3.15 installation is missing {name} under {root}")
    for name, expected in PINNED_SHA256.items():
        path = root / name
        info = path.stat()
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if _verified_digest(path, stamp) != expected:
            raise ValueError(f"Rosetta 3.15 installation checksum mismatch for {name} under {root}")


def _run(
    command: list[str],
    work: Path,
    output: str,
    context: ExecutionContext,
    *,
    separate_errors: bool = False,
) -> int:
    started = monotonic()
    context.checkpoint()
    with (
        (work / output).open("wb") as stdout,
        (work / f"{output}.stderr").open("wb") as stderr,
        Popen(
            command,
            cwd=work,
            stdin=DEVNULL,
            stdout=stdout,
            stderr=stderr if separate_errors else STDOUT,
            env={**environ, "TMPDIR": str(work)},
        ) as process,
    ):
        try:
            while True:
                context.checkpoint()
                try:
                    status = process.wait(timeout=0.2)
                    break
                except TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
        if status:
            failure_log = work / (f"{output}.stderr" if separate_errors else output)
            with failure_log.open("rb") as failure:
                failure.seek(max(0, failure_log.stat().st_size - 4096))
                tail = failure.read().decode(errors="replace").strip()
            raise RuntimeError(f"{Path(command[0]).name} exited with status {status}: {tail}")
    return round((monotonic() - started) * 1000)


def _predict_secondary_structure_uncached(root: Path, work: Path, context: ExecutionContext) -> int:
    psipred = root / "psipred"
    first = _run(
        [str(psipred / "bin/seq2mtx"), "query.fasta"],
        work,
        "query.mtx",
        context,
        separate_errors=True,
    )
    second = _run(
        [
            str(psipred / "bin/psipred"),
            "query.mtx",
            *[
                str(psipred / f"data/{name}")
                for name in ("weights.dat", "weights.dat2", "weights.dat3")
            ],
        ],
        work,
        "query.ss",
        context,
        separate_errors=True,
    )
    third = _run(
        [
            str(psipred / "bin/psipass2"),
            str(psipred / "data/weights_p2.dat"),
            "1",
            "1.0",
            "1.0",
            "query.ss2",
            "query.ss",
        ],
        work,
        "query.horiz",
        context,
        separate_errors=True,
    )
    return first + second + third


def _pick_fragments_uncached(
    root: Path,
    work: Path,
    context: ExecutionContext,
    denied_pdb: Path | None,
) -> int:
    # Rosetta's BestFragmentsProtocol example weights without the native RMSD diagnostic.
    (work / "picker.wghts").write_text(
        "RamaScore 400 2.0 - predA\nSecondarySimilarity 350 1.0 - predA\n",
        encoding="ascii",
    )
    command = [
        str(root / "bin/fragment_picker"),
        "-database",
        str(root / "database"),
        "-in:file:fasta",
        "query.fasta",
        "-in:file:vall",
        str(root / "vall.jul19.2011.gz"),
        "-frags:ss_pred",
        "query.ss2",
        "predA",
        "-frags:scoring:config",
        "picker.wghts",
        "-frags:bounded_protocol",
        "-frags:frag_sizes",
        "3",
        "9",
        "-frags:n_candidates",
        str(FRAGMENTS_PER_POSITION),
        "-frags:n_frags",
        str(FRAGMENTS_PER_POSITION),
        "-out:file:frag_prefix",
        "query",
        "-multithreading:total_threads",
        "1",
        "-frags:j",
        "1",
        "-constant_seed",
        "-jran",
        "1111111",
    ]
    if denied_pdb is not None:
        command.extend(("-frags:denied_pdb", str(denied_pdb.resolve(strict=True))))
    return _run(command, work, "fragment_picker.log", context)


def _query_sequence(work: Path) -> str:
    lines = (work / "query.fasta").read_text(encoding="ascii").splitlines()
    if len(lines) != 2 or lines[0] != ">query" or not lines[1]:
        raise ValueError("Native preparation requires the exact query FASTA")
    return lines[1]


def _validate_ss2(work: Path, sequence: str) -> None:
    rows = [
        line.split()
        for line in (work / "query.ss2").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if len(rows) != len(sequence):
        raise ValueError("PSIPRED cache has a different residue count")
    for index, (letter, row) in enumerate(zip(sequence, rows, strict=True), 1):
        if len(row) != 6 or int(row[0]) != index or row[1] != letter or row[2] not in "CHE":
            raise ValueError("PSIPRED cache does not describe the exact sequence")
        probabilities = tuple(map(float, row[3:]))
        if any(not isfinite(value) or not 0 <= value <= 1 for value in probabilities):
            raise ValueError("PSIPRED cache contains invalid probabilities")
        # PSIPRED emits independent confidence scores, not normalized probabilities.
        if sum(probabilities) <= 0:
            raise ValueError("PSIPRED confidence scores have zero total")


def _predict_secondary_structure(root: Path, work: Path, context: ExecutionContext) -> int:
    started = monotonic()
    sequence = _query_sequence(work)
    psipred = root / "psipred"
    dependencies = [
        *(f"bin/{name}" for name in ("seq2mtx", "psipred", "psipass2")),
        *(
            f"data/{name}"
            for name in ("weights.dat", "weights.dat2", "weights.dat3", "weights_p2.dat")
        ),
    ]
    cached_preparation(
        "psipred",
        {
            "sequence": sequence,
            "fasta_sha256": fingerprint(work / "query.fasta"),
            "protocol": "psipred-single-sequence-4.1-pass2-1-1.0-1.0-v1",
            "dependencies": {name: fingerprint(psipred / name) for name in dependencies},
        },
        work,
        ("query.mtx", "query.ss", "query.ss2", "query.horiz"),
        lambda: _predict_secondary_structure_uncached(root, work, context),
        lambda path: _validate_ss2(path, sequence),
        context,
    )
    return round((monotonic() - started) * 1000)


def _validate_fragments(work: Path, sequence: str) -> None:
    for length in (3, 9):
        expected_position = 1
        rows = 0
        neighbors = None
        with (work / f"query.{FRAGMENTS_PER_POSITION}.{length}mers").open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                if line.lstrip().startswith("position:"):
                    if neighbors is not None and rows != neighbors * length:
                        raise ValueError("Incomplete native fragment position")
                    match = re.fullmatch(r"\s*position:\s+(\d+)\s+neighbors:\s+(\d+)\s*", line)
                    if match is None or int(match[1]) != expected_position:
                        raise ValueError("Unordered native fragment positions")
                    neighbors = int(match[2])
                    if neighbors != FRAGMENTS_PER_POSITION:
                        raise ValueError("Unexpected native fragment library depth")
                    expected_position += 1
                    rows = 0
                else:
                    parts = line.split()
                    if neighbors is None or len(parts) != 8:
                        raise ValueError("Malformed native fragment residue")
                    if any(not isfinite(float(angle)) for angle in parts[-3:]):
                        raise ValueError("Nonfinite native fragment angle")
                    rows += 1
        if (
            neighbors is None
            or rows != neighbors * length
            or expected_position != len(sequence) - length + 2
        ):
            raise ValueError("Incomplete native fragment library")


def _pick_fragments(
    root: Path,
    work: Path,
    context: ExecutionContext,
    denied_pdb: Path | None,
) -> int:
    started = monotonic()
    sequence = _query_sequence(work)
    _validate_ss2(work, sequence)
    cached_preparation(
        "rosetta-fragments",
        {
            "sequence": sequence,
            "fasta_sha256": fingerprint(work / "query.fasta"),
            "ss2_sha256": fingerprint(work / "query.ss2"),
            "protocol": "best-fragments-demo-predA-3-9-bounded-200-seed1111111-v1",
            "depth": FRAGMENTS_PER_POSITION,
            "picker_sha256": fingerprint(root / "bin/fragment_picker"),
            "image_sha256": fingerprint(root / "rosetta-image-manifest.json"),
            "libraries": {
                path.name: fingerprint(path) for path in sorted((root / "bin").glob("*.so*"))
            },
            # Native picker logs confirm fa_standard initialization and RamaScore
            # reads from these trees. No folding score/other sampling data is used.
            # residue_types.txt declares these four supporting type sets. The
            # standard query/VALL alphabet never requests CCD fallback components.
            "chemical_sha256": {
                name: tree_fingerprint(root / "database/chemical" / name, context)
                for name in (
                    "residue_type_sets/fa_standard",
                    "atom_type_sets/fa_standard",
                    "element_sets/default",
                    "mm_atom_type_sets/fa_standard",
                    "orbital_type_sets/fa_standard",
                )
            },
            "rama_sha256": tree_fingerprint(
                root / "database/sampling/fragpicker_rama_tables", context
            ),
            "vall_sha256": fingerprint(root / "vall.jul19.2011.gz"),
            "denied_pdb_sha256": fingerprint(denied_pdb) if denied_pdb is not None else None,
        },
        work,
        (
            f"query.{FRAGMENTS_PER_POSITION}.3mers",
            f"query.{FRAGMENTS_PER_POSITION}.9mers",
            "picker.wghts",
        ),
        lambda: _pick_fragments_uncached(root, work, context, denied_pdb),
        lambda path: _validate_fragments(path, sequence),
        context,
    )
    return round((monotonic() - started) * 1000)


def _completed_decoys(work: Path) -> list[tuple[float, Path]]:
    header: list[str] = []
    completed: list[tuple[float, Path]] = []
    for line in (work / "scores.fsc").read_text(encoding="ascii").splitlines():
        parts = line.split()
        if not parts or parts[0] != "SCORE:":
            continue
        if parts[-1] == "description":
            header = parts[1:]
            continue
        row = dict(zip(header, parts[1:], strict=True))
        name = row["description"]
        if name.startswith(("F_", "P_", "C_", "X_")) or Path(name).name != name:
            continue
        file = work / f"{name}.pdb"
        if not file.is_file():
            raise RuntimeError(f"Rosetta score {name} has no matching PDB")
        score = float(row.get("total_score", row.get("score", "nan")))
        if not isfinite(score):
            raise RuntimeError(f"Rosetta score {name} has no finite total")
        completed.append((score, file))
    return completed


def _select_decoy(work: Path) -> tuple[Path, float, int]:
    completed = _completed_decoys(work)
    if not completed:
        raise RuntimeError("Rosetta produced no successful, refined decoy")
    score, model = min(completed)
    return model, score, len(completed)


def _weighted_components(pdb: bytes) -> dict[str, float]:
    """Rosetta writes weighted native pose scores in its optional PDB energy block."""
    _, marker, table = pdb.partition(b"#BEGIN_POSE_ENERGIES_TABLE")
    if not marker:
        return {}
    rows = table.splitlines()
    if len(rows) < 4 or not rows[1].startswith(b"label ") or not rows[3].startswith(b"pose "):
        raise ValueError("Rosetta PDB energy table has an unexpected layout")
    columns = rows[1].decode("ascii").split()[1:-1]
    weighted = rows[3].split()[1:-1]
    return dict(zip(columns, map(float, weighted), strict=True))


def _fold_command(root: Path, cycle_multiplier: int, decoy_count: int, seed: int) -> list[str]:
    return [
        str(root / "bin/AbinitioRelax"),
        "-database",
        str(root / "database"),
        "-in:file:fasta",
        "query.fasta",
        "-in:file:frag3",
        f"query.{FRAGMENTS_PER_POSITION}.3mers",
        "-in:file:frag9",
        f"query.{FRAGMENTS_PER_POSITION}.9mers",
        "-abinitio:relax",
        "-relax:fast",
        "-abinitio:use_filters",
        "false",
        "-abinitio:increase_cycles",
        str(cycle_multiplier),
        "-abinitio:rg_reweight",
        "0.5",
        "-abinitio:rsd_wt_helix",
        "0.5",
        "-abinitio:rsd_wt_loop",
        "0.5",
        "-nstruct",
        str(decoy_count),
        "-out:pdb",
        "-out:path",
        ".",
        "-out:sf",
        "scores.fsc",
        "-multithreading:total_threads",
        "1",
        "-constant_seed",
        "-jran",
        str(seed),
    ]


@dataclass(frozen=True)
class _Decoy:
    seed: int
    elapsed_ms: int
    score: float | None
    model: Path | None
    tracer_seconds: dict[str, int] | None
    centroid_trials: int | None


_TRACER_TIME = r"\[([0-9: -]+):\]"
_INIT_MARKER = re.compile(rf"^core\.init: {_TRACER_TIME} ", re.MULTILINE)
_CENTROID_MARKER = re.compile(
    rf"^protocols\.abinitio: {_TRACER_TIME} *\n=+\n +(Stage [1-5]|Finished Abinitio)",
    re.MULTILINE,
)
_FINISHED_MARKER = re.compile(
    rf"^protocols\.abinitio\.AbrelaxApplication: {_TRACER_TIME} Finished \S+ in \d+ seconds\.",
    re.MULTILINE,
)
_FASTRELAX_MARKER = re.compile(
    rf"^protocols\.relax\.FastRelax: {_TRACER_TIME} CMD: (repeat|endrepeat)\s",
    re.MULTILINE,
)
_TRIAL_COUNT = re.compile(r"^protocols\.moves\.TrialCounter: [^\n]*?trials=\s*(\d+)", re.MULTILINE)
_CENTROID_BOUNDARIES = ("Stage 1", "Stage 2", "Stage 3", "Stage 4", "Finished Abinitio")
_INTERVALS = ("stage_1", "stage_2", "stage_3", "stage_4", "full_atom_and_output")


def _tracer_time(stamp: str) -> datetime | None:
    try:
        return datetime.strptime(re.sub(r"([-:]) +", r"\1", stamp), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _tracer_stage_seconds(contents: str) -> dict[str, int] | None:
    """Read whole-second wall intervals from native tracer boundaries."""
    markers = _CENTROID_MARKER.findall(contents)
    final = _FINISHED_MARKER.findall(contents)
    if tuple(label for _, label in markers) != _CENTROID_BOUNDARIES or len(final) != 1:
        return None
    stamps = [stamp for stamp, _ in markers] + final
    times = [time for stamp in stamps if (time := _tracer_time(stamp)) is not None]
    if len(times) != len(stamps):
        return None
    deltas = [int((end - start).total_seconds()) for start, end in pairwise(times)]
    if min(deltas) < 0:
        return None
    intervals = dict(zip(_INTERVALS, deltas, strict=True))

    initial = _INIT_MARKER.search(contents)
    init_time = _tracer_time(initial[1]) if initial is not None else None
    if init_time is not None and init_time <= times[0]:
        intervals["initialization_before_stage_1"] = int((times[0] - init_time).total_seconds())

    relax = _FASTRELAX_MARKER.findall(contents)
    if relax and relax[0][1] == "repeat" and relax[-1][1] == "endrepeat":
        start = _tracer_time(relax[0][0])
        end = _tracer_time(relax[-1][0])
        if start is not None and end is not None and times[-2] <= start <= end <= times[-1]:
            intervals["full_atom_before_fast_relax"] = int((start - times[-2]).total_seconds())
            intervals["fast_relax_script"] = int((end - start).total_seconds())
            intervals["finalization_after_fast_relax"] = int((times[-1] - end).total_seconds())
    return intervals


def _abinitio_frag9(source: Path, context: ExecutionContext) -> Path:
    """Share a fold-only copy of the 9mers kept by Rosetta's pinned legacy fragment reader."""
    if source.stat().st_size == 0:
        return source
    compact = source.with_name(f"abinitio.{ABINITIO_9MER_DEPTH}.9mers")
    try:
        with source.open("rb") as stream, compact.open("wb") as output:
            for position, header in enumerate(stream, 1):
                context.checkpoint()
                match = _PICKER_POSITION.fullmatch(header)
                blank = stream.readline()
                if (
                    match is None
                    or int(match[2]) != position
                    or int(match[3]) != FRAGMENTS_PER_POSITION
                    or blank != b"\n"
                ):
                    raise ValueError("Unexpected Rosetta fragment position layout")
                output.write(match[1] + str(ABINITIO_9MER_DEPTH).rjust(len(match[3])).encode())
                output.writelines((b"\n", blank))
                for rank in range(FRAGMENTS_PER_POSITION):
                    rows = list(islice(stream, 10))
                    if (
                        len(rows) != 10
                        or rows[-1] != b"\n"
                        or any(len(row) < 22 or not row.startswith(b" ") for row in rows[:-1])
                    ):
                        raise ValueError("Unexpected Rosetta fragment residue layout")
                    if rank < ABINITIO_9MER_DEPTH:
                        output.writelines(rows)
    except ValueError:
        compact.unlink()
        return source
    return compact


def _fold_parallel(
    root: Path,
    work: Path,
    parameters: RosettaParameters,
    seed: int,
    context: ExecutionContext,
    *,
    progress: Callable[[int], None] | None = None,
) -> tuple[Path, float, int, dict[str, tuple[str, JsonValue]]]:
    # The odd stride gives distinct signed-int-compatible seeds, including at wraparound.
    seeds = [(seed + index * 1_000_003) % 2**31 for index in range(parameters.decoy_count)]
    # The admitted app poses and archived 106-residue control used <560 MiB per child.
    worker_count = native_worker_count(len(seeds), 768 * 1024**2, default_limit=8)
    fasta_name, frag3_name, frag9_name = FOLD_INPUTS
    frag9 = _abinitio_frag9(work / frag9_name, context)

    def run(item: tuple[int, int], child_context: ExecutionContext) -> _Decoy:
        index, decoy_seed = item
        directory = work / f"decoy-{index + 1:03d}"
        directory.mkdir()
        for name in (fasta_name, frag3_name):
            (directory / name).symlink_to(Path("..") / name)
        (directory / frag9_name).symlink_to(Path("..") / frag9.name)
        command = _fold_command(root, parameters.cycle_multiplier, 1, decoy_seed)
        command.extend(("-out:chtimestamp", "-out:no_color"))
        elapsed_ms = _run(command, directory, "AbinitioRelax.log", child_context)
        completed = _completed_decoys(directory)
        if len(completed) > 1:
            raise RuntimeError("Rosetta produced more than one successful decoy for a single seed")
        score, model = completed[0] if completed else (None, None)
        log = (directory / "AbinitioRelax.log").read_text(encoding="ascii", errors="replace")
        trials = _TRIAL_COUNT.findall(log)
        return _Decoy(
            decoy_seed,
            elapsed_ms,
            score,
            model,
            _tracer_stage_seconds(log),
            sum(map(int, trials)) if trials else None,
        )

    results = run_native_tasks(enumerate(seeds), context, worker_count, run, progress=progress)
    valid = [
        (result.score, result.model, result.seed)
        for result in results
        if result.score is not None and result.model is not None
    ]
    if not valid:
        raise RuntimeError("Rosetta produced no successful, refined decoy")
    score, model, selected_seed = min(valid, key=lambda result: result[0])
    metrics = {
        "native_worker_count": ("count", worker_count),
        "native_selected_seed": ("integer", selected_seed),
        "native_decoy_scores": ("REU", [result.score for result in results]),
        "native_decoy_seeds": ("integer", seeds),
        "native_decoy_elapsed": ("ms", [result.elapsed_ms for result in results]),
        "native_decoy_tracer_intervals": ("s", [result.tracer_seconds for result in results]),
        "native_decoy_centroid_trials": ("count", [result.centroid_trials for result in results]),
    }
    return model, score, len(valid), metrics


def _predict(
    snapshot: RunSnapshot,
    context: ExecutionContext,
    root: Path,
    work: Path,
    *,
    denied_pdb: Path | None = None,
) -> NativePrediction:
    parameters = RosettaParameters.model_validate(snapshot.parameters)
    started = monotonic()

    def stage(name: str, step: int) -> None:
        context.publish(
            RunProgress(
                stage=name,
                stage_version=snapshot.implementation_version,
                step=step,
                evaluations=0,
                elapsed_ms=round((monotonic() - started) * 1000),
            )
        )

    stage("secondary_structure", 0)
    (work / "query.fasta").write_text(f">query\n{snapshot.sequence}\n", encoding="ascii")
    ss_ms = _predict_secondary_structure(root, work, context)
    stage("fragment_picking", 1)
    fragment_ms = _pick_fragments(root, work, context, denied_pdb)
    stage("fold_and_refine", 2)
    # Rosetta's -jran option parses a C++ signed integer.
    seed = snapshot.seed % 2**31
    fold_metrics: dict[str, tuple[str, JsonValue]] = {}
    if snapshot.implementation_version == ROSETTA_PARALLEL_VERSION:
        fold_started = monotonic()
        model, score, decoys, fold_metrics = _fold_parallel(
            root,
            work,
            parameters,
            seed,
            context,
            progress=lambda count: stage("fold_and_refine", 2 + count),
        )
        fold_ms = round((monotonic() - fold_started) * 1000)
    else:
        fold_ms = _run(
            _fold_command(root, parameters.cycle_multiplier, parameters.decoy_count, seed),
            work,
            "AbinitioRelax.log",
            context,
        )
        model, score, decoys = _select_decoy(work)
    pdb = model.read_bytes()
    metrics = {
        name: Metric(
            method="rosetta_abrelax",
            method_version=snapshot.implementation_version,
            units=units,
            value=value,
        )
        for name, (units, value) in {
            "native_seed": ("integer", seed),
            "decoy_count": ("count", decoys),
            "secondary_structure_elapsed": ("ms", ss_ms),
            "fragment_picking_elapsed": ("ms", fragment_ms),
            "fold_and_relax_elapsed": ("ms", fold_ms),
            **fold_metrics,
        }.items()
    }
    return NativePrediction(
        pdb=pdb,
        objective=Objective(
            total=score,
            units="REU",
            raw_components={},
            weighted_components=_weighted_components(pdb),
        ),
        metrics=metrics,
    )


def predict(snapshot: RunSnapshot, context: ExecutionContext) -> NativePrediction:
    root = _root()
    require_scientific_storage(root)
    _require_installation(root)
    with TemporaryDirectory(prefix="proteinlab-rosetta-", dir=native_scratch()) as directory:
        return _predict(snapshot, context, root, Path(directory))


def _execute(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    return native_result(snapshot, predict(snapshot, context))


def rosetta_solver(*, legacy: bool = False, parallel: bool = False) -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    if legacy and parallel:
        raise ValueError("The legacy Rosetta version uses serial decoys")
    version = ROSETTA_PARALLEL_VERSION if parallel else ROSETTA_VERSION
    policy = "rosetta-multicore-v1" if parallel else POLICY_VERSION
    if legacy:
        version = "rosetta-3.15-abrelax-v1"
        policy = "rosetta-single-sequence-v1"
    return InstalledSolver(
        algorithm_id="rosetta",
        implementation_version=version,
        parameter_schema_version=SCHEMA_VERSION,
        default_policy_version=policy,
        science=SCIENCE,
        parameter_model=RosettaParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(
            max_evaluations=1, max_wall_ms=600_000 if legacy else 1_800_000
        ),
        max_budget=ExecutionBudget(max_evaluations=1, max_wall_ms=3_600_000),
        min_sequence_length=9,
        execute=_execute,
    )


def installed_rosetta() -> "InstalledSolver | None":
    try:
        root = _root()
        require_scientific_storage(root)
        _require_installation(root)
    except (OSError, ValueError):
        return None
    return rosetta_solver()
