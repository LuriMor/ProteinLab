"""Local Rosetta 3.15 fragment assembly and FastRelax."""

from functools import lru_cache
from hashlib import file_digest
from math import isfinite
from os import R_OK, X_OK, access, environ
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
    Objective,
    Representation,
    RunProgress,
    RunSnapshot,
    ScientificVersions,
    SolverResult,
)
from proteinlab.engine.native_output import NativePrediction, native_result
from proteinlab.engine.scientific_storage import (
    native_scratch,
    require_scientific_assets,
    scientific_asset,
)

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

ROSETTA_VERSION = "rosetta-3.15-abrelax-v2"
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
DEFAULT_ROOT = scientific_asset("backend/engines/rosetta/install")
FRAGMENTS_PER_POSITION = 200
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


@lru_cache(maxsize=64)
def _verified_digest(path: Path, stamp: tuple[int, ...]) -> str:
    """Rehash changed inputs while reusing checks on immutable installed assets."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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


def _predict_secondary_structure(root: Path, work: Path, context: ExecutionContext) -> int:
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


def _pick_fragments(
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


def _select_decoy(work: Path) -> tuple[Path, float, int]:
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
    fold_ms = _run(
        [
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
            str(parameters.cycle_multiplier),
            "-abinitio:rg_reweight",
            "0.5",
            "-abinitio:rsd_wt_helix",
            "0.5",
            "-abinitio:rsd_wt_loop",
            "0.5",
            "-nstruct",
            str(parameters.decoy_count),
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
        ],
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
        for name, units, value in (
            ("native_seed", "integer", seed),
            ("decoy_count", "count", decoys),
            ("secondary_structure_elapsed", "ms", ss_ms),
            ("fragment_picking_elapsed", "ms", fragment_ms),
            ("fold_and_relax_elapsed", "ms", fold_ms),
        )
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
    require_scientific_assets(root)
    _require_installation(root)
    with TemporaryDirectory(prefix="proteinlab-rosetta-", dir=native_scratch()) as directory:
        return _predict(snapshot, context, root, Path(directory))


def _execute(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    return native_result(snapshot, predict(snapshot, context))


def rosetta_solver(*, legacy: bool = False) -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    return InstalledSolver(
        algorithm_id="rosetta",
        implementation_version="rosetta-3.15-abrelax-v1" if legacy else ROSETTA_VERSION,
        parameter_schema_version=SCHEMA_VERSION,
        default_policy_version="rosetta-single-sequence-v1" if legacy else POLICY_VERSION,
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
        require_scientific_assets(root)
        _require_installation(root)
    except (OSError, ValueError):
        return None
    return rosetta_solver()
