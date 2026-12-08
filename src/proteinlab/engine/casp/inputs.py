"""Local, auditable biological inputs for the original CASP search.

No network calls or native folding are performed. Optional alignments and SS2
files must describe the exact submitted sequence. Scientific writes stay on E:.
"""

import json
import logging
from dataclasses import dataclass
from hashlib import sha256
from os import environ
from pathlib import Path
from subprocess import DEVNULL, Popen, SubprocessError, TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic, time

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

from proteinlab.engine.casp.alignment_cache import MAX_ALIGNMENT_BYTES, retained_alignment
from proteinlab.engine.contracts import ExecutionContext, normalize_sequence
from proteinlab.engine.fragment_library import FragmentLibrary, load_fragment_library
from proteinlab.engine.scientific_storage import (
    SCIENTIFIC_MOUNT,
    SCIENTIFIC_READ_ROOT,
    native_scratch,
    require_scientific_storage,
)

log = logging.getLogger(__name__)

DEFAULT_FRAGMENT_PATH = (
    SCIENTIFIC_READ_ROOT or SCIENTIFIC_MOUNT
) / ".local/evidence/scientific-folding/empirical-fragments-v2.json"
DEFAULT_FRAGMENT_SHA256 = "884fa984eea006c6f0b0b40cd06677df77e5686d3085064ea1dcbffd26d547d5"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
MAX_ALIGNMENT_ROWS = 256


@dataclass(frozen=True, slots=True)
class Fragment:
    start: int
    angles: np.ndarray
    source_id: str = ""


@dataclass(frozen=True, slots=True)
class PreparedInput:
    sequence: str
    fragments: tuple[Fragment, ...]
    provenance: dict
    profile: np.ndarray | None = None  # weighted probabilities, ALPHABET columns
    secondary: np.ndarray | None = None  # normalized PSIPRED C,H,E confidence scores


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    result.setflags(write=False)
    return result


def _homology_rows(sequence: str, alignments: list) -> str:
    """Project validated pairwise HHsearch matches onto exact query columns."""
    lines = [">query", sequence]
    for alignment in alignments:
        row = ["-"] * len(sequence)
        position = alignment.query_start - 1
        for query, template in zip(
            alignment.query_aligned, alignment.template_aligned, strict=True
        ):
            if query != "-":
                row[position] = template
                position += 1
        lines.extend([f">{alignment.template_id}", "".join(row)])
    return "\n".join(lines) + "\n"


def _local_alignment(sequence: str, context: ExecutionContext) -> tuple[np.ndarray | None, dict]:
    """Search the existing seven-chain catalogue; no structure coordinates used.

    This is sparse curated homology, not a deep evolutionary alignment. It uses
    exactly the existing RosettaCM sequence coverage gates and HHR validator.
    """
    from proteinlab.engine.rosetta_cm import (
        DEFAULT_LIBRARY,
        DEFAULT_ROOT,
        EXECUTABLES,
        LIBRARY_DIGEST,
        MAX_E_VALUE,
        MIN_COVERAGE,
        MIN_PROBABILITY,
        _select_alignments,
        _verify,
    )

    root = Path(environ.get("PROTEINLAB_ROSETTA_CM_ROOT", str(DEFAULT_ROOT)))
    library = Path(environ.get("PROTEINLAB_ROSETTA_CM_LIBRARY", str(DEFAULT_LIBRARY)))
    executable = root / "hhsuite/bin/hhsearch"
    meta = {
        "method": "HHsearch3.3 curated seven-chain sequence catalogue",
        "search_method": "HHsearch3.3 curated seven-chain sequence catalogue",
        "scope": "shallow curated homology; same coverage as RosettaCM; not a deep evolutionary MSA",
        "minimum_probability_percent": MIN_PROBABILITY,
        "maximum_e_value": MAX_E_VALUE,
        "minimum_query_coverage": MIN_COVERAGE,
        "catalogue_sha256": LIBRARY_DIGEST,
        "network_requests": 0,
    }
    if not executable.is_file() or not (library / "manifest.json").is_file():
        return None, {**meta, "status": "unavailable", "reason": "local HH-suite catalogue absent"}
    _verify(executable, EXECUTABLES["hhsuite/bin/hhsearch"])
    _verify(library / "manifest.json", LIBRARY_DIGEST)
    manifest = json.loads((library / "manifest.json").read_bytes())
    for filename, digest in manifest["files"].items():
        _verify(library / filename, digest)
    key = sha256((sequence + LIBRARY_DIGEST + "|hhsearch-sequence-only-v1").encode()).hexdigest()
    cache = SCIENTIFIC_MOUNT / ".local/casp-input-cache"
    require_scientific_storage(cache)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / f"{key}.homology.json"
    if target.is_file():
        saved = json.loads(target.read_text())
        if 0 <= time() - saved["created_unix"] < 7 * 86400:
            if saved["a3m"] is None:
                return None, {**meta, **saved["provenance"], "status": "cached-no-hit"}
            with TemporaryDirectory(prefix="casp-msa-read-", dir=native_scratch()) as directory:
                path = Path(directory) / "query.a3m"
                path.write_text(saved["a3m"])
                profile, info = _alignment(path, sequence)
            return profile, {**meta, **saved["provenance"], **info, "status": "cached-shallow"}
    remaining = context.remaining_seconds()
    allowance = 2.0 if remaining is None else min(2.0, remaining * 0.1)
    if allowance < 0.05:
        return None, {**meta, "status": "skipped", "reason": "remaining input budget too small"}
    started = monotonic()
    with TemporaryDirectory(prefix="casp-homology-", dir=native_scratch()) as directory:
        work = Path(directory)
        (work / "query.fasta").write_text(f">query\n{sequence}\n")
        command = [
            str(executable.resolve()),
            "-i",
            "query.fasta",
            "-d",
            str((library / "templates").resolve()),
            "-cpu",
            "1",
            "-o",
            "search.hhr",
            "-aliw",
            "1000",
            "-hide_cons",
            "-hide_dssp",
            "-hide_pred",
        ]
        with Popen(
            command,
            cwd=work,
            stdout=DEVNULL,
            stderr=DEVNULL,
            stdin=DEVNULL,
            env={**environ, "TMPDIR": str(work)},
        ) as process:
            try:
                while process.poll() is None:
                    context.checkpoint()
                    if monotonic() - started >= allowance:
                        return None, {**meta, "status": "timeout", "seconds_limit": allowance}
                    try:
                        process.wait(timeout=min(0.05, allowance))
                    except TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if process.returncode:
                return None, {**meta, "status": "failed", "exit_code": process.returncode}
        selected = _select_alignments(
            (work / "search.hhr").read_text(), sequence, manifest["templates"], limit=7
        )
        a3m = _homology_rows(sequence, selected) if selected else None
        meta.update(
            {
                "status": "generated-shallow" if selected else "no-hit",
                "hits": [
                    {
                        "id": hit.template_id,
                        "e_value": hit.e_value,
                        "probability_percent": hit.probability,
                        "query_coverage": hit.aligned_residues / len(sequence),
                    }
                    for hit in selected
                ],
                "seconds": monotonic() - started,
            }
        )
        temporary = work / "cache.json"
        temporary.write_text(json.dumps({"created_unix": time(), "a3m": a3m, "provenance": meta}))
        temporary.replace(target)
        if a3m is None:
            return None, meta
        path = work / "query.a3m"
        path.write_text(a3m)
        profile, info = _alignment(path, sequence)
        return profile, {**meta, **info}


def _alignment(path: Path, sequence: str) -> tuple[np.ndarray, dict]:
    """Project A3M lowercase insertions, then exact-query weighted frequencies.

    Sequence weights are inverse counts within 80% identity of each aligned
    sequence, counting only mutually nongap columns. This is a declared MSA
    redundancy convention, not a calibrated contact predictor.
    """
    with path.open("rb") as stream:
        return _alignment_payload(stream.read(MAX_ALIGNMENT_BYTES + 1), sequence)


def _alignment_payload(payload: bytes, sequence: str) -> tuple[np.ndarray, dict]:
    """Build a profile from one immutable, bounded A3M byte snapshot."""
    if len(payload) > MAX_ALIGNMENT_BYTES:
        raise ValueError("A3M exceeds the 16 MiB input bound")
    records: list[str] = []
    current: list[str] | None = None
    for line in payload.decode("ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if current is not None:
                records.append("".join(current))
            current = []
        elif current is None:
            raise ValueError("A3M requires FASTA headers")
        else:
            current.append("".join(c for c in line.strip() if not c.islower() and c != "."))
    if current is not None:
        records.append("".join(current))
    if not records or records[0] != sequence:
        raise ValueError("A3M first projected row must equal the exact query")
    if any(len(row) != len(sequence) or set(row) - set(ALPHABET + "-X") for row in records):
        raise ValueError("A3M rows must match query columns and use standard residues/gaps/X")
    total = len(records)
    records = records[:MAX_ALIGNMENT_ROWS]
    codes = {code: i for i, code in enumerate(ALPHABET)}
    numeric = np.array([[codes.get(c, -1) for c in row] for row in records], dtype=np.int16)
    counts = np.zeros(len(records), dtype=np.float64)
    for i, row in enumerate(numeric):
        common = (row[None, :] >= 0) & (numeric >= 0)
        coverage = common.sum(axis=1)
        identical = ((numeric == row[None, :]) & common).sum(axis=1)
        # Require overlap of at least half the query; shallow overlaps do not
        # make two otherwise unrelated sequences count as redundant.
        counts[i] = np.count_nonzero(
            (coverage >= len(sequence) / 2) & (identical >= 0.8 * np.maximum(coverage, 1))
        )
    weights = 1 / np.maximum(counts, 1)
    profile = np.zeros((len(sequence), len(ALPHABET)), dtype=np.float64)
    for index in range(len(ALPHABET)):
        profile[:, index] = ((numeric == index) * weights[:, None]).sum(axis=0)
    profile /= profile.sum(axis=1, keepdims=True)  # exact query covers every column
    return _readonly(profile), {
        "sha256": sha256(payload).hexdigest(),
        "rows_received": total,
        "rows_used": len(records),
        "row_limit": MAX_ALIGNMENT_ROWS,
        "effective_depth": float(weights.sum()),
        "weight_identity_threshold": 0.8,
        "minimum_pair_overlap_fraction": 0.5,
        "method": "inverse-neighbor-count; gap-aware 80% identity; weighted column frequencies",
        "database_date": "unknown; not certified historical",
    }


def _secondary(path: Path, sequence: str) -> np.ndarray:
    rows = []
    letters = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 6 or fields[0] != str(len(rows) + 1):
            raise ValueError("SS2 requires consecutive six-column residue rows")
        letters.append(fields[1])
        if fields[2] not in "CHE":
            raise ValueError("Invalid SS2 predicted state")
        rows.append([float(x) for x in fields[3:]])
    values = np.asarray(rows, dtype=np.float64)
    if "".join(letters) != sequence or values.shape != (len(sequence), 3):
        raise ValueError("SS2 sequence does not equal submitted sequence")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid SS2 probabilities")
    if (values.sum(axis=1) <= 0).any():
        raise ValueError("SS2 confidence rows must have positive total")
    return _readonly(values / values.sum(axis=1, keepdims=True))


def _local_secondary(sequence: str, context: ExecutionContext) -> tuple[np.ndarray | None, dict]:
    from proteinlab.engine.rosetta_native import (
        PINNED_SHA256,
        _predict_secondary_structure,
        _root,
    )

    root = _root()
    # Reuse only the SS predictor, never Rosetta folding/picking binaries.
    if not (root / "psipred/bin/psipred").is_file():
        return None, {"status": "unavailable", "reason": "PSIPRED not installed"}
    for name, expected in PINNED_SHA256.items():
        if (
            name.startswith("psipred/data/")
            and sha256((root / name).read_bytes()).hexdigest() != expected
        ):
            raise ValueError("PSIPRED model checksum mismatch")
    key = sha256(
        (sequence + "|psipred-4.1-single-sequence-normalized-confidence-v2").encode()
    ).hexdigest()
    cache = SCIENTIFIC_MOUNT / ".local/casp-input-cache"
    require_scientific_storage(cache)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / f"{key}.ss2"
    if target.is_file():
        return _secondary(target, sequence), {
            "status": "cached",
            "sha256": sha256(target.read_bytes()).hexdigest(),
            "method": "PSIPRED4.1-single-sequence; row-normalized confidence, not calibrated probabilities",
            "model_hashes": {k: v for k, v in PINNED_SHA256.items() if k.startswith("psipred/")},
        }
    with TemporaryDirectory(prefix="casp-ss-", dir=native_scratch()) as directory:
        work = Path(directory)
        (work / "query.fasta").write_text(">query\n" + sequence + "\n")
        milliseconds = _predict_secondary_structure(root, work, context)
        output = work / "query.ss2"
        values = _secondary(output, sequence)
        # Rename a completed, validated file atomically; concurrent readers never
        # see partial contents. Separate work directories avoid writer collision.
        temporary = work / "validated.ss2"
        temporary.write_bytes(output.read_bytes())
        temporary.replace(target)
    return values, {
        "status": "generated",
        "method": "PSIPRED4.1-single-sequence; row-normalized confidence, not calibrated probabilities",
        "milliseconds": milliseconds,
        "sha256": sha256(target.read_bytes()).hexdigest(),
        "model_hashes": {k: v for k, v in PINNED_SHA256.items() if k.startswith("psipred/")},
    }


def _exclude_homologs(sequence: str, library: FragmentLibrary) -> tuple[FragmentLibrary, list[str]]:
    """Conservative sequence screen against reconstructed contiguous donor spans."""
    donors: dict[str, dict[int, str]] = {}
    for fragment in library.fragments:
        origin = json.loads(fragment.provenance_json)
        identifier = origin.get("pdb_id", fragment.identifier)
        start = origin.get("residue_start")
        if not isinstance(start, int):
            raise TypeError("Fragment requires mapped experimental residue provenance")
        positions = donors.setdefault(identifier, {})
        for i, letter in enumerate(fragment.sequence, start):
            if i in positions and positions[i] != letter:
                raise ValueError("Conflicting donor residue sequences")
            positions[i] = letter
    excluded = []
    aligner = PairwiseAligner(mode="local")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    for identifier, positions in donors.items():
        # Breaks remain X, so a discontinuous donor cannot become a joined motif.
        donor = "".join(positions.get(i, "X") for i in range(min(positions), max(positions) + 1))
        alignment = next(iter(aligner.align(sequence, donor)), None)
        if alignment is None:
            continue
        aligned_query, aligned_donor = str(alignment[0]), str(alignment[1])
        pairs = [
            (a, b)
            for a, b in zip(aligned_query, aligned_donor, strict=True)
            if a != "-" and b != "-"
        ]
        matches = sum(a == b for a, b in pairs)
        if (
            pairs
            and len(pairs) >= 0.65 * min(len(sequence), len(donor))
            and matches / len(pairs) > 0.30
        ):
            excluded.append(identifier)
    retained = tuple(
        f
        for f in library.fragments
        if json.loads(f.provenance_json).get("pdb_id", f.identifier) not in excluded
    )
    return FragmentLibrary(library.schema_version, library.source_sha256, retained), excluded


def _placements(
    sequence: str, library: FragmentLibrary, profile: np.ndarray | None
) -> tuple[Fragment, ...]:
    matrix = substitution_matrices.load("BLOSUM62")
    scores = np.array([[matrix[a, b] for b in ALPHABET] for a in ALPHABET])
    index = {code: i for i, code in enumerate(ALPHABET)}
    query = np.eye(20)[[index[c] for c in sequence]] if profile is None else profile
    compatibility = query @ scores
    result = []
    for width in sorted(
        {len(f.sequence) for f in library.fragments if len(f.sequence) <= len(sequence)}
    ):
        donors = [f for f in library.fragments if len(f.sequence) == width]
        encoded = np.array([[index[c] for c in f.sequence] for f in donors])
        for start in range(len(sequence) - width + 1):
            ranked = compatibility[start + np.arange(width)[None, :], encoded].sum(axis=1)
            for selected in np.argsort(-ranked, kind="stable")[:3]:
                donor = donors[int(selected)]
                angles = _readonly(np.column_stack((donor.phi_radians, donor.psi_radians)))
                result.append(Fragment(start, angles, donor.identifier))
    return tuple(result)


def prepare(
    sequence: str,
    *,
    context: ExecutionContext | None = None,
    fragment_path: Path | None = None,
    fragment_sha256: str | None = None,
    alignment_path: Path | None = None,
    secondary_path: Path | None = None,
    use_local_cache: bool = True,
    recover_optional: bool = False,
) -> PreparedInput:
    """Prepare local modern-retrospective inputs; no online provider is implicit.

    Explicit malformed inputs fail. An absent optional default fragment install
    leaves an empty fragment set so the engine can use torsion-prior moves.
    """
    sequence = normalize_sequence(sequence)
    context = context or ExecutionContext()
    context.checkpoint()
    key = sha256(sequence.encode()).hexdigest()
    provenance: dict = {
        "schema": "proteinlab-casp-input-v1",
        "sequence_sha256": key,
        "evaluation_scope": "modern retrospective; no historical cutoff certification",
        "network_requests": 0,
    }
    profile = None
    if alignment_path is not None:
        profile, provenance["alignment"] = _alignment(Path(alignment_path), sequence)
        provenance["alignment"]["status"] = "explicit-user-alignment"
    elif use_local_cache:
        payload, intake = retained_alignment(sequence, context)
        if payload is not None:
            profile, weighted = _alignment_payload(payload, sequence)
            provenance["alignment"] = {
                **weighted,
                **intake,
                "weighting_method": weighted["method"],
                "database_date": intake["database"]["snapshot_date"],
            }
        else:
            loose = SCIENTIFIC_MOUNT / f".local/casp-input-cache/{key}.a3m"
            if loose.is_file():
                try:
                    require_scientific_storage(loose)
                    profile, provenance["alignment"] = _alignment(loose, sequence)
                    provenance["alignment"].update(
                        {
                            "status": "cached-unverified-alignment",
                            "source_validation": "exact query and format only; no source receipt",
                            "database_date": "unknown; not certified historical",
                            "quality_limit": "unverified provenance/date; depth is not contact accuracy",
                        }
                    )
                except (OSError, ValueError) as error:
                    if not recover_optional:
                        raise
                    log.warning("Skipping rejected local CASP alignment: %s", error)
                    provenance["alignment"] = {"status": "unavailable", "reason": str(error)}
            else:
                try:
                    profile, provenance["alignment"] = _local_alignment(sequence, context)
                except (OSError, ValueError, SubprocessError, KeyError) as error:
                    if not recover_optional:
                        raise
                    log.warning("Skipping optional local CASP alignment: %s", error)
                    provenance["alignment"] = {"status": "unavailable", "reason": str(error)}
            provenance["alignment"]["retained_intake"] = intake
    else:
        provenance["alignment"] = {"status": "unavailable", "method": "query-only BLOSUM62"}
    secondary = None
    if secondary_path is not None:
        secondary = _secondary(Path(secondary_path), sequence)
        provenance["secondary"] = {
            "status": "provided",
            "sha256": sha256(Path(secondary_path).read_bytes()).hexdigest(),
        }
    elif use_local_cache:
        try:
            secondary, provenance["secondary"] = _local_secondary(sequence, context)
        except (OSError, ValueError, SubprocessError) as error:
            if not recover_optional:
                raise
            log.warning("Skipping optional CASP secondary input: %s", error)
            provenance["secondary"] = {"status": "unavailable", "reason": str(error)}
    else:
        provenance["secondary"] = {"status": "disabled"}
    path = DEFAULT_FRAGMENT_PATH if fragment_path is None else Path(fragment_path)
    fragments: tuple[Fragment, ...] = ()
    try:
        if path.is_file():
            expected = DEFAULT_FRAGMENT_SHA256 if fragment_path is None else fragment_sha256
            library = load_fragment_library(path, expected_sha256=expected)
            library, excluded = _exclude_homologs(sequence, library)
            fragments = _placements(sequence, library, profile)
            provenance["fragments"] = {
                "sha256": library.source_sha256,
                "donors_retained": len(library.fragments),
                "placements": len(fragments),
                "excluded_source_ids": excluded,
                "homolog_screen": ">30% aligned identity covering >=65% shorter sequence; local BLOSUM62 -11/-1",
                "ranking": "weighted-profile BLOSUM62" if profile is not None else "BLOSUM62",
                "donors_per_window": 3,
                "source_ids": sorted({f.source_id for f in fragments}),
            }
        elif fragment_path is not None:
            raise FileNotFoundError(path)
        else:
            provenance["fragments"] = {"status": "unavailable", "fallback": "engine torsion priors"}
    except (OSError, ValueError, KeyError) as error:
        if not recover_optional or fragment_path is not None:
            raise
        log.warning("Skipping optional CASP fragment library: %s", error)
        provenance["fragments"] = {"status": "unavailable", "reason": str(error)}
    context.checkpoint()
    return PreparedInput(sequence, fragments, provenance, profile, secondary)
