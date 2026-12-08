"""Local HHsearch template retrieval, RosettaCM hybridization and full-atom relaxation."""

import json
import re
from dataclasses import dataclass
from os import X_OK, access, environ
from pathlib import Path
from shutil import copyfile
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
from proteinlab.engine.rosetta_native import (
    FRAGMENTS_PER_POSITION,
    _pick_fragments,
    _predict_secondary_structure,
    _run,
    _select_decoy,
    _verified_digest,
    _weighted_components,
)
from proteinlab.engine.rosetta_native import (
    _require_installation as _require_rosetta,
)
from proteinlab.engine.rosetta_native import (
    _root as _rosetta_root,
)
from proteinlab.engine.scientific_storage import (
    native_scratch,
    require_scientific_assets,
    scientific_asset,
)

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

ROSETTA_CM_VERSION = "rosetta-3.15-cm-hhsuite-3.3-v1"
SCHEMA_VERSION = "rosetta-cm-v1"
POLICY_VERSION = "rosetta-cm-small-domain-v1"
LIBRARY_VERSION = "rcsb-small-domain-demo-v1"
LIBRARY_DIGEST = "ce44d59cf4adc89136b1569b7bfa5f122e5ce06b6aa8b2fdb1e90521928f4e62"
DEFAULT_ROOT = scientific_asset("backend/engines/rosettacm/install")
DEFAULT_LIBRARY = scientific_asset("backend/scientific_data/rosettacm/library")
SCIENCE = ScientificVersions(
    chemistry="rosetta-3.15-fa_standard",
    geometry="rosetta-3.15-partial-thread-hybridize-fastrelax",
    score="rosetta-3.15-score3-score4-smooth-cart-ref2015",
    datasets={
        "hhsuite": "3.3.0-avx2-linux",
        "template_library": f"sha256:{LIBRARY_DIGEST}",
        "template_library_scope": LIBRARY_VERSION,
        "rosetta_image": "sha256:588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064",
        "vall": "2011-07-19-git:c0a8ba9630dce4fd5625817dde76f126b38fe9d1",
        "psipred": "4.1-git:aba0c2a0caf88174c59959ee3fd0466da235eec9",
    },
)
EXECUTABLES = {
    "bin/partial_thread": "9606bfb5dad9d1acae920d6140f913e6d3591452789378c9e7f21208278dbcb6",
    "bin/rosetta_scripts": "5d90fa1a71626b3d6fa74086baab1a535ae30a0136087af9da5b4813de556bc1",
    "hhsuite/bin/hhsearch": "5d707d4e8309dfd62f1a8b43de1e9483ca88333955a8ba4856b5f994a5608df8",
}
MATCH = re.compile(r"^([QT])\s+\S+\s+(\d+)\s+([ACDEFGHIKLMNPQRSTVWYX-]+)\s+(\d+)\s+\(\d+\)$")
MIN_PROBABILITY = 90.0
MAX_E_VALUE = 0.01
MIN_COVERAGE = 0.65


class NoTemplateMatch(ValueError):
    """The local template library had no sufficiently supported coordinate match."""


class RosettaCMParameters(Contract):
    decoy_count: int = Field(default=3, strict=True, ge=1, le=20, title="Decoys")
    template_count: int = Field(default=3, strict=True, ge=1, le=5, title="Maximum templates")


@dataclass(frozen=True)
class Alignment:
    template_id: str
    probability: float
    e_value: float
    query_start: int
    template_start: int
    query_aligned: str
    template_aligned: str

    @property
    def aligned_residues(self) -> int:
        return sum(
            q != "-" and t != "-"
            for q, t in zip(self.query_aligned, self.template_aligned, strict=True)
        )


def _verify(path: Path, expected: str) -> None:
    info = path.stat()
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    if _verified_digest(path, stamp) != expected:
        raise ValueError(f"RosettaCM installation checksum mismatch for {path}")


def _installation() -> tuple[Path, Path, Path, dict]:
    root = Path(environ.get("PROTEINLAB_ROSETTA_CM_ROOT", str(DEFAULT_ROOT))).resolve()
    library = Path(environ.get("PROTEINLAB_ROSETTA_CM_LIBRARY", str(DEFAULT_LIBRARY))).resolve()
    rosetta = _rosetta_root()
    _require_rosetta(rosetta)
    for filename, digest in EXECUTABLES.items():
        path = root / filename
        if not access(path, X_OK):
            raise FileNotFoundError(f"RosettaCM executable is missing or not executable: {path}")
        _verify(path, digest)
    for weights, digest in {
        "score3": "6e60d9330c8c60b753f0822e8f903ebc0b744e90ac82b4ff5b31341fd971a63a",
        "score4_smooth_cart": "d6ae5fb5d64f082a5e0cf54c3a3ce52b164f86985d93807d4046c66b81bc9c0e",
        "ref2015_cart": "b2105111afb6329c5e47cad04c24b0e33b9e498639befe664c849aaceda5d097",
    }.items():
        _verify(rosetta / "database/scoring/weights" / f"{weights}.wts", digest)
    _verify(
        root / "hhsuite/data/context_data.crf",
        "06fffe206eb02f8526807de9d3588f4850823cdcfbe25c1604831ea9c1f05d67",
    )
    manifest_file = library / "manifest.json"
    _verify(manifest_file, LIBRARY_DIGEST)
    manifest = json.loads(manifest_file.read_bytes())
    for name, digest in manifest["files"].items():
        _verify(library / name, digest)
    for identifier, record in manifest["templates"].items():
        _verify(library / "coordinates" / f"{identifier}.pdb", record["coordinate_sha256"])
    return root, rosetta, library, manifest["templates"]


def _alignments(report: str) -> list[Alignment]:
    alignments = []
    for block in re.split(r"(?m)^No \d+\s*$", report)[1:]:
        lines = block.strip().splitlines()
        if len(lines) < 2 or not lines[0].startswith(">"):
            raise ValueError("Unrecognized HHsearch alignment header")
        template_id = lines[0][1:].split()[0]
        properties = dict(re.findall(r"(\w+(?:-\w+)?)=([^\s]+)", lines[1]))
        records: dict[str, list[tuple[int, str, int]]] = {"Q": [], "T": []}
        for line in lines[2:]:
            match = MATCH.fullmatch(line)
            if match:
                kind, start, aligned, end = match.groups()
                records[kind].append((int(start), aligned, int(end)))
        if not records["Q"] or not records["T"]:
            raise ValueError(f"HHsearch did not supply pairwise alignment for {template_id}")
        sequences = {}
        for kind, chunks in records.items():
            previous_end = chunks[0][0] - 1
            for start, aligned, end in chunks:
                if start != previous_end + 1 or start + len(aligned.replace("-", "")) - 1 != end:
                    raise ValueError(f"Invalid HHsearch alignment coordinates for {template_id}")
                previous_end = end
            sequences[kind] = "".join(aligned for _, aligned, _ in chunks)
        if len(sequences["Q"]) != len(sequences["T"]):
            raise ValueError(f"HHsearch alignment has mismatched column counts for {template_id}")
        alignments.append(
            Alignment(
                template_id,
                float(properties["Probab"]),
                float(properties["E-value"]),
                records["Q"][0][0],
                records["T"][0][0],
                sequences["Q"],
                sequences["T"],
            )
        )
    return alignments


def _select_alignments(report: str, query: str, templates: dict, limit: int) -> list[Alignment]:
    selected: dict[str, Alignment] = {}
    for alignment in _alignments(report):
        record = templates.get(alignment.template_id)
        if (
            record is None
            or alignment.template_id in selected
            or alignment.probability < MIN_PROBABILITY
            or alignment.e_value > MAX_E_VALUE
            or alignment.aligned_residues / len(query) < MIN_COVERAGE
        ):
            continue
        template = record["sequence"]
        for sequence, aligned, offset in (
            (query, alignment.query_aligned, alignment.query_start - 1),
            (template, alignment.template_aligned, alignment.template_start - 1),
        ):
            letters = aligned.replace("-", "")
            if sequence[offset : offset + len(letters)] != letters:
                raise ValueError(
                    f"Sequence and coordinate alignment disagree for {alignment.template_id}"
                )
        selected[alignment.template_id] = alignment
        if len(selected) == limit:
            break
    return list(selected.values())


def _protocol(threaded_files: list[str]) -> str:
    templates = "\n".join(
        f'<Template pdb="{file}" cst_file="AUTO" weight="1.0"/>' for file in threaded_files
    )
    return f"""<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="stage1" weights="score3">
      <Reweight scoretype="atom_pair_constraint" weight="0.5"/>
    </ScoreFunction>
    <ScoreFunction name="stage2" weights="score4_smooth_cart">
      <Reweight scoretype="atom_pair_constraint" weight="0.5"/>
    </ScoreFunction>
    <ScoreFunction name="fullatom" weights="ref2015_cart">
      <Reweight scoretype="atom_pair_constraint" weight="0.5"/>
    </ScoreFunction>
    <ScoreFunction name="relax_cart" weights="ref2015_cart"/>
    <ScoreFunction name="output" weights="ref2015"/>
  </SCOREFXNS>
  <MOVERS>
    <Hybridize name="assemble" stage1_scorefxn="stage1" stage2_scorefxn="stage2"
               fa_scorefxn="fullatom" batch="1">
      <Fragments three_mers="query.{FRAGMENTS_PER_POSITION}.3mers"
                 nine_mers="query.{FRAGMENTS_PER_POSITION}.9mers"/>
      {templates}
    </Hybridize>
    <FastRelax name="refine" scorefxn="relax_cart"/>
  </MOVERS>
  <PROTOCOLS>
    <Add mover="assemble"/>
    <Add mover="refine"/>
  </PROTOCOLS>
  <OUTPUT scorefxn="output"/>
</ROSETTASCRIPTS>
"""


def _predict(
    snapshot: RunSnapshot,
    context: ExecutionContext,
    work: Path,
    installation: tuple[Path, Path, Path, dict],
    *,
    denied_pdb: Path | None = None,
) -> NativePrediction:
    root, rosetta, library, templates = installation
    parameters = RosettaCMParameters.model_validate(snapshot.parameters)
    started = monotonic()

    def stage(name: str, step: int) -> None:
        context.publish(
            RunProgress(
                stage=name,
                stage_version=ROSETTA_CM_VERSION,
                step=step,
                evaluations=0,
                elapsed_ms=round((monotonic() - started) * 1000),
            )
        )

    stage("template_search", 0)
    (work / "query.fasta").write_text(f">query\n{snapshot.sequence}\n", encoding="ascii")
    search_ms = _run(
        [
            str(root / "hhsuite/bin/hhsearch"),
            "-i",
            "query.fasta",
            "-d",
            str(library / "templates"),
            "-cpu",
            "1",
            "-o",
            "search.hhr",
            "-aliw",
            "1000",
            "-hide_cons",
            "-hide_dssp",
            "-hide_pred",
        ],
        work,
        "hhsearch.log",
        context,
    )
    selected = _select_alignments(
        (work / "search.hhr").read_text(encoding="utf-8"),
        snapshot.sequence,
        templates,
        parameters.template_count,
    )
    if not selected:
        raise NoTemplateMatch(
            f"HHsearch found no usable homolog in local template library {LIBRARY_VERSION}."
        )

    stage("partial_threading", 1)
    threaded = []
    thread_ms = 0
    seed = snapshot.seed % (2**31 - 1) + 1
    for index, alignment in enumerate(selected, 1):
        name = f"tpl{index:02d}"
        copyfile(library / "coordinates" / f"{alignment.template_id}.pdb", work / f"{name}.pdb")
        (work / f"{name}.grishin").write_text(
            f"## query {name}_thread\n# HHsearch\nscores_from_program: 0\n"
            f"{alignment.query_start - 1} {alignment.query_aligned}\n"
            f"{alignment.template_start - 1} {alignment.template_aligned}\n--\n",
            encoding="ascii",
        )
        thread_ms += _run(
            [
                str(root / "bin/partial_thread"),
                "-database",
                str(rosetta / "database"),
                "-in:file:fasta",
                "query.fasta",
                "-in:file:alignment",
                f"{name}.grishin",
                "-in:file:template_pdb",
                f"{name}.pdb",
                "-constant_seed",
                "-jran",
                str(seed),
            ],
            work,
            f"{name}_thread.log",
            context,
        )
        threaded_filename = f"{name}_thread.pdb"
        if not (work / threaded_filename).is_file():
            raise RuntimeError(f"Rosetta partial_thread did not produce {alignment.template_id}")
        threaded.append(threaded_filename)

    stage("fragment_picking", 2)
    secondary_ms = _predict_secondary_structure(rosetta, work, context)
    picker_ms = _pick_fragments(rosetta, work, context, denied_pdb)

    stage("hybridize_and_refine", 3)
    (work / "hybridize.xml").write_text(_protocol(threaded), encoding="ascii")
    fold_ms = _run(
        [
            str(root / "bin/rosetta_scripts"),
            "-database",
            str(rosetta / "database"),
            "-in:file:fasta",
            "query.fasta",
            "-parser:protocol",
            "hybridize.xml",
            "-default_max_cycles",
            "200",
            "-dualspace",
            "-nstruct",
            str(parameters.decoy_count),
            "-out:pdb",
            "-out:file:scorefile",
            "scores.fsc",
            "-constant_seed",
            "-jran",
            str(seed),
        ],
        work,
        "rosetta_scripts.log",
        context,
    )
    decoy, score, decoy_count = _select_decoy(work)
    model = decoy.read_bytes()
    template_records = [
        {
            "id": alignment.template_id,
            "query_coverage": alignment.aligned_residues / len(snapshot.sequence),
            "hhsearch_probability_percent": alignment.probability,
            "hhsearch_e_value": alignment.e_value,
            "query_start": alignment.query_start,
            "template_start": alignment.template_start,
            "query_alignment": alignment.query_aligned,
            "template_alignment": alignment.template_aligned,
            "source_url": templates[alignment.template_id]["source_url"],
        }
        for alignment in selected
    ]
    data = (
        ("template_count", "count", len(template_records)),
        ("selected_templates", "records", template_records),
        ("template_search_elapsed", "ms", search_ms),
        ("partial_threading_elapsed", "ms", thread_ms),
        ("secondary_structure_elapsed", "ms", secondary_ms),
        ("fragment_picking_elapsed", "ms", picker_ms),
        ("fold_and_relax_elapsed", "ms", fold_ms),
        ("decoy_count", "count", decoy_count),
        ("native_seed", "integer", seed),
    )
    return NativePrediction(
        pdb=model,
        objective=Objective(
            total=score,
            units="REU",
            raw_components={},
            weighted_components=_weighted_components(model),
        ),
        metrics={
            name: Metric(
                method="rosetta_cm", method_version=ROSETTA_CM_VERSION, units=units, value=value
            )
            for name, units, value in data
        },
    )


def predict(snapshot: RunSnapshot, context: ExecutionContext) -> NativePrediction:
    installation = _installation()
    require_scientific_assets(*installation[:3])
    with TemporaryDirectory(prefix="proteinlab-rosetta-cm-", dir=native_scratch()) as directory:
        return _predict(snapshot, context, Path(directory), installation)


def _execute(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    return native_result(snapshot, predict(snapshot, context))


def rosetta_cm_solver() -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    return InstalledSolver(
        algorithm_id="rosetta-cm",
        implementation_version=ROSETTA_CM_VERSION,
        parameter_schema_version=SCHEMA_VERSION,
        default_policy_version=POLICY_VERSION,
        science=SCIENCE,
        parameter_model=RosettaCMParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=1, max_wall_ms=600_000),
        max_budget=ExecutionBudget(max_evaluations=1, max_wall_ms=3_600_000),
        min_sequence_length=9,
        execute=_execute,
    )


def installed_rosetta_cm() -> "InstalledSolver | None":
    try:
        installation = _installation()
        require_scientific_assets(*installation[:3])
    except (OSError, ValueError):
        return None
    return rosetta_cm_solver()
