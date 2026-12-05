"""Independent monomer Cα agreement against an explicitly mapped reference."""

import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from math import cbrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import ArrayLike, NDArray

from proteinlab.engine.contracts import RESIDUES
from proteinlab.engine.diagnostics import CONTACT_CUTOFF_ANGSTROM, MIN_SEQUENCE_SEPARATION

METRICS_VERSION = "ca-reference-agreement-v1"
LDDT_RADIUS_ANGSTROM = 15.0
LDDT_THRESHOLDS_ANGSTROM = (0.5, 1.0, 2.0, 4.0)
MIN_SUPERPOSITION_PAIRS = 3
USALIGN_VERSION = "20261019"
USALIGN_SOURCE_COMMIT = "23f14ffcf8647f2dc1c0e01043db3a7f3a661c28"

FloatArray = NDArray[np.float64]
ResiduePair = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Correspondence:
    # Zero-based positions in the supplied model and reference sequences, respectively.
    residue_pairs: tuple[ResiduePair, ...]
    ca_pairs: tuple[ResiduePair, ...]
    model_length: int
    reference_length: int
    model_resolved_ca: int
    reference_resolved_ca: int
    identical_residues: int

    @property
    def sequence_identity(self) -> float | None:
        return self.identical_residues / len(self.residue_pairs) if self.residue_pairs else None

    @property
    def aligned_model_coverage(self) -> float:
        return len(self.residue_pairs) / self.model_length

    @property
    def aligned_reference_coverage(self) -> float:
        return len(self.residue_pairs) / self.reference_length

    @property
    def model_coverage(self) -> float:
        return len(self.ca_pairs) / self.model_length

    @property
    def reference_coverage(self) -> float:
        return len(self.ca_pairs) / self.reference_length


@dataclass(frozen=True, slots=True)
class Superposition:
    rmsd_angstrom: float
    rotation: FloatArray
    translation_angstrom: FloatArray

    def apply(self, coordinates: ArrayLike) -> FloatArray:
        """Map model coordinates to reference coordinates as row vectors."""
        return np.asarray(coordinates, dtype=np.float64) @ self.rotation + self.translation_angstrom


@dataclass(frozen=True, slots=True)
class LocalDistanceAgreement:
    score: float | None
    scores_by_reference_residue: tuple[float | None, ...]
    eligible_pairs: int
    observed_model_pairs: int
    eligible_pairs_by_reference_residue: tuple[int, ...]
    passed_threshold_tests: int
    inclusion_radius_angstrom: float = LDDT_RADIUS_ANGSTROM
    thresholds_angstrom: tuple[float, ...] = LDDT_THRESHOLDS_ANGSTROM
    minimum_reference_index_separation: int = 1
    atom_name: str = "CA"


@dataclass(frozen=True, slots=True)
class ContactAgreement:
    eligible_pairs: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None
    cutoff_angstrom: float = CONTACT_CUTOFF_ANGSTROM
    minimum_sequence_separation: int = MIN_SEQUENCE_SEPARATION
    atom_name: str = "CA"


@dataclass(frozen=True, slots=True)
class TMScore:
    score: float
    normalized_reference_length: int
    matched_ca: int
    scale_angstrom: float
    tool_version: str = USALIGN_VERSION
    source_commit: str = USALIGN_SOURCE_COMMIT


@dataclass(frozen=True, slots=True)
class StructuralAgreement:
    correspondence: Correspondence
    superposition: Superposition | None
    lddt_ca: LocalDistanceAgreement
    contacts_ca: ContactAgreement
    tm_score: TMScore | None
    tm_score_unavailable: str | None
    method_version: str = METRICS_VERSION


class TMScoreUnavailable(RuntimeError):
    """The configured optimizer could not evaluate this comparison."""


def _coordinates(sequence: str, coordinate_rows: ArrayLike) -> tuple[FloatArray, NDArray[np.bool_]]:
    if not sequence or not set(sequence) <= RESIDUES:
        raise ValueError("Supply a nonempty standard amino acid sequence")
    rows = np.asarray(coordinate_rows, dtype=np.float64)
    if rows.shape != (len(sequence), 3):
        raise ValueError("Supply one Cα coordinate row per original sequence position")
    present = np.isfinite(rows).all(axis=1)
    if not np.all(present | np.isnan(rows).all(axis=1)):
        raise ValueError("A missing Cα must be an all-NaN row")
    return rows, present


def _residue_pairs(
    model: str, reference: str, pairs: Sequence[ResiduePair] | None
) -> tuple[ResiduePair, ...]:
    if pairs is None:
        if model != reference:
            raise ValueError("Nonidentical sequences require explicit residue correspondence")
        return tuple((index, index) for index in range(len(reference)))
    ordered = []
    last_model, last_reference = -1, -1
    for model_index, reference_index in pairs:
        if not (
            isinstance(model_index, (int, np.integer))
            and not isinstance(model_index, bool)
            and isinstance(reference_index, (int, np.integer))
            and not isinstance(reference_index, bool)
            and last_model < model_index < len(model)
            and last_reference < reference_index < len(reference)
        ):
            raise ValueError(
                "Residue correspondence must be strictly increasing and within both chains"
            )
        ordered.append((int(model_index), int(reference_index)))
        last_model, last_reference = model_index, reference_index
    return tuple(ordered)


def kabsch_ca(model: ArrayLike, reference: ArrayLike) -> Superposition | None:
    """Least-squares proper rigid fit on supplied corresponding finite rows in Å."""
    source = np.asarray(model, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("Kabsch requires paired coordinate rows of shape (n, 3)")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Kabsch requires finite coordinates")
    if len(source) < MIN_SUPERPOSITION_PAIRS:
        return None
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    x, y = source - source_center, target - target_center
    covariance = x.T @ y
    u, singular, vt = np.linalg.svd(covariance)
    # A unique spatial orientation requires at least two independent axes.
    if singular[1] <= np.finfo(np.float64).eps * 3 * singular[0]:
        return None
    correction = np.eye(3)
    correction[-1, -1] = 1.0 if np.linalg.det(u @ vt) > 0 else -1.0
    rotation = u @ correction @ vt
    translation = target_center - source_center @ rotation
    difference = x @ rotation - y
    rmsd = float(np.sqrt(np.sum(difference**2) / len(source)))
    rotation.setflags(write=False)
    translation.setflags(write=False)
    return Superposition(rmsd, rotation, translation)


def _lddt_ca(
    projected: FloatArray, reference: FloatArray, reference_present: NDArray[np.bool_]
) -> LocalDistanceAgreement:
    # Distances are counted once globally and once at each of their two local sites.
    indices = np.flatnonzero(reference_present)
    eligible = np.zeros(len(reference), dtype=np.int64)
    passed = np.zeros_like(eligible)
    observed_pairs = 0
    for offset, first in enumerate(indices[:-1]):
        second = indices[offset + 1 :]
        target_distance = np.linalg.norm(reference[first] - reference[second], axis=1)
        within_radius = target_distance < LDDT_RADIUS_ANGSTROM
        second, target_distance = second[within_radius], target_distance[within_radius]
        model_distance = np.linalg.norm(projected[first] - projected[second], axis=1)
        observed_pairs += int(np.count_nonzero(np.isfinite(model_distance)))
        error = np.abs(model_distance - target_distance)
        # NaN marks missing predicted coordinates. Those pairs fail every threshold.
        counts = np.count_nonzero(error[:, None] < LDDT_THRESHOLDS_ANGSTROM, axis=1)
        eligible[first] += len(second)
        eligible[second] += 1
        passed[first] += counts.sum()
        passed[second] += counts
    total = int(eligible.sum())
    thresholds = len(LDDT_THRESHOLDS_ANGSTROM)
    return LocalDistanceAgreement(
        score=float(passed.sum() / (total * thresholds)) if total else None,
        scores_by_reference_residue=tuple(
            float(hits / (count * thresholds)) if count else None
            for hits, count in zip(passed, eligible, strict=True)
        ),
        eligible_pairs=total // 2,
        observed_model_pairs=observed_pairs,
        eligible_pairs_by_reference_residue=tuple(map(int, eligible)),
        passed_threshold_tests=int(passed.sum()) // 2,
    )


def _contacts_ca(
    model: FloatArray, reference: FloatArray, pairs: tuple[ResiduePair, ...]
) -> ContactAgreement:
    model_indices, ref_indices = np.asarray(pairs, dtype=np.intp).reshape(-1, 2).T
    start, end = np.triu_indices(len(pairs), k=1)
    allowed = (model_indices[end] - model_indices[start] >= MIN_SEQUENCE_SEPARATION) & (
        ref_indices[end] - ref_indices[start] >= MIN_SEQUENCE_SEPARATION
    )
    start, end = start[allowed], end[allowed]
    m = (
        np.linalg.norm(model[model_indices[start]] - model[model_indices[end]], axis=1)
        < CONTACT_CUTOFF_ANGSTROM
    )
    r = (
        np.linalg.norm(reference[ref_indices[start]] - reference[ref_indices[end]], axis=1)
        < CONTACT_CUTOFF_ANGSTROM
    )
    tp = int(np.count_nonzero(m & r))
    fp = int(np.count_nonzero(m & ~r))
    fn = int(np.count_nonzero(~m & r))
    return ContactAgreement(
        eligible_pairs=len(start),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    )


def _write_tm_trace(path: Path, coordinates: FloatArray) -> None:
    if len(coordinates) > 9999:
        raise TMScoreUnavailable("The matched Cα trace exceeds the US-align PDB adapter limit")
    # Independently centering both traces preserves the fit and leaves room for PDB fields.
    centered = coordinates - coordinates.mean(axis=0)
    lines = []
    for index, row in enumerate(centered, start=1):
        fields = [f"{value:8.3f}" for value in row]
        if any(len(field) > 8 for field in fields):
            raise TMScoreUnavailable("Centered coordinates exceed the US-align PDB field limits")
        # These are transient Cα points. The consensus pair ordinal is the only atom key.
        lines.append(
            f"ATOM  {index:5}  CA  ALA A{index:4}    {''.join(fields)}  1.00  0.00           C  "
        )
    path.write_text("\n".join((*lines, "TER", "END", "")), encoding="ascii")


def _tm_score_ca(
    model: FloatArray, reference: FloatArray, length: int, executable: Path
) -> TMScore:
    with TemporaryDirectory(prefix="proteinlab-tmscore-") as directory:
        work = Path(directory)
        _write_tm_trace(work / "model.pdb", model)
        _write_tm_trace(work / "reference.pdb", reference)
        try:
            result = subprocess.run(
                [
                    str(executable.resolve()),
                    "model.pdb",
                    "reference.pdb",
                    "-TMscore",
                    "1",
                    "-u",
                    str(length),
                ],
                cwd=work,
                capture_output=True,
                text=True,
                encoding="ascii",
                env={"LC_ALL": "C"},
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError) as error:
            raise TMScoreUnavailable(
                "The configured US-align executable could not complete"
            ) from error
    if f"US-align (Version {USALIGN_VERSION})" not in result.stdout:
        raise TMScoreUnavailable("The US-align executable does not report the supported version")
    aligned = re.search(r"Aligned length=\s*(\d+),", result.stdout)
    normalized = re.search(
        r"TM-score\s*=\s*([0-9.]+)\s*\(normalized by user-specified L=([0-9.]+) and d0=([0-9.]+)\)",
        result.stdout,
    )
    if aligned is None or normalized is None or int(aligned[1]) != len(model):
        raise TMScoreUnavailable("US-align did not report the requested fixed correspondence")
    score, reported_length, reported_scale = map(float, normalized.groups())
    # Final protein scale in US-align param_set.h, checked against its rounded output.
    scale = max(0.5, 1.24 * cbrt(length - 15) - 1.8)
    if (
        reported_length != length
        or not 0 <= score <= len(model) / length + 0.000005
        or abs(scale - reported_scale) > 0.00500001
    ):
        raise TMScoreUnavailable("US-align did not report a valid reference-normalized TM-score")
    return TMScore(score, length, len(model), scale)


def compare_ca(
    model_sequence: str,
    reference_sequence: str,
    model_ca_angstrom: ArrayLike,
    reference_ca_angstrom: ArrayLike,
    *,
    residue_pairs: Sequence[ResiduePair] | None = None,
    usalign_executable: Path | None = None,
) -> StructuralAgreement:
    """Evaluate Cα-only metrics given confirmed ordered monomer correspondence.

    The reference sequence is the full target for normalization, including positions
    without modeled Cα. Missing coordinates use all-NaN rows. An implicit identity
    map is allowed only when the complete sequences are equal. Reference-directed
    lDDT-Cα penalizes missing model coordinates, and contact agreement uses the same
    fully observed nonlocal pairs in both structures.
    """
    model, model_present = _coordinates(model_sequence, model_ca_angstrom)
    reference, reference_present = _coordinates(reference_sequence, reference_ca_angstrom)
    pairs = _residue_pairs(model_sequence, reference_sequence, residue_pairs)
    paired_ca = tuple((i, j) for i, j in pairs if model_present[i] and reference_present[j])
    sites = Correspondence(
        pairs,
        paired_ca,
        len(model),
        len(reference),
        int(model_present.sum()),
        int(reference_present.sum()),
        sum(model_sequence[i] == reference_sequence[j] for i, j in pairs),
    )
    model_indices, reference_indices = np.asarray(paired_ca, dtype=np.intp).reshape(-1, 2).T
    source, target = model[model_indices], reference[reference_indices]
    projected = np.full_like(reference, np.nan)
    projected[reference_indices] = source
    superposition = kabsch_ca(source, target)
    tm = None
    unavailable = None
    if len(source) < MIN_SUPERPOSITION_PAIRS:
        unavailable = "At least three corresponding Cα atoms are required"
    elif usalign_executable is None:
        unavailable = "The pinned US-align executable is not configured"
    else:
        try:
            tm = _tm_score_ca(source, target, len(reference), usalign_executable)
        except TMScoreUnavailable as error:
            unavailable = str(error)
    return StructuralAgreement(
        sites,
        superposition,
        _lddt_ca(projected, reference, reference_present),
        _contacts_ca(model, reference, paired_ca),
        tm,
        unavailable,
    )
