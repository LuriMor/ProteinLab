"""Periodic empirical Top8000 contour guidance, with no probability-density assumption."""

from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from io import BytesIO
from math import degrees, floor, isfinite, pi, radians
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.chemistry import asset, dataset_version
from proteinlab.engine.geometry import BackboneModel, Torsions, wrap_angle

GRID_BINS = 180
GRID_FIRST_CENTER_DEG = -179
GRID_STEP_DEG = 2
FAVORED_CONTOUR = 0.02


class Category(StrEnum):
    GENERAL = "general"
    GLY = "gly"
    ILEVAL = "ileval"
    PREPRO = "prepro"
    CISPRO = "cispro"
    TRANSPRO = "transpro"


class ContourRegion(StrEnum):
    FAVORED = "favored"
    ALLOWED = "allowed"
    OUTLIER = "outlier"


GRID_NAMES = {
    Category.GENERAL: "general-noGPIVpreP",
    Category.GLY: "gly-sym",
    Category.ILEVAL: "ileval-nopreP",
    Category.PREPRO: "prepro-noGP",
    Category.CISPRO: "cispro",
    Category.TRANSPRO: "transpro",
}


@dataclass(frozen=True, slots=True)
class Observation:
    category: Category
    contour: float
    region: ContourRegion


def reference_version() -> str:
    return dataset_version("ramachandran")


def category_for(sequence: str, index: int, omega: float | None) -> Category | None:
    """Context for an evaluable site in a normalized sequence, using incoming omega."""
    if not 0 <= index < len(sequence):
        raise IndexError("Sequence index is out of range")
    if index == 0 or index == len(sequence) - 1:
        return None
    code = sequence[index]
    if code == "G":
        return Category.GLY
    if code == "P":
        if omega is None:
            return None
        if not isfinite(omega):
            raise ValueError("Proline omega must be finite")
        return Category.CISPRO if abs(wrap_angle(omega)) < pi / 2 else Category.TRANSPRO
    if sequence[index + 1] == "P":
        return Category.PREPRO
    if code in "IV":
        return Category.ILEVAL
    return Category.GENERAL


@cache
def _tables() -> dict[Category, NDArray[np.float64]]:
    results = {}
    with ZipFile(BytesIO(asset("ramachandran.zip"))) as bundle:
        for category, suffix in GRID_NAMES.items():
            payload = bundle.read(f"rama8000-{suffix}.data")
            header = payload.splitlines()[:6]
            expected = b"-180.0 180.0 180 true"
            if not header[3].endswith(expected) or not header[4].endswith(expected):
                raise ValueError(f"Unknown periodic contour grid for {category}")
            raw = np.loadtxt(BytesIO(payload), dtype=np.float64)
            indexes = (raw[:, :2] - GRID_FIRST_CENTER_DEG) / GRID_STEP_DEG
            if (
                not np.isfinite(raw).all()
                or (raw[:, 2] < 0).any()
                or (raw[:, 2] > 1).any()
                or (indexes < 0).any()
                or (indexes >= GRID_BINS).any()
                or not np.array_equal(indexes, np.floor(indexes))
            ):
                raise ValueError(f"Invalid coordinates or scores in contour grid {category}")
            i, j = indexes.astype(np.intp).T
            if len(np.unique(i * GRID_BINS + j)) != len(raw):
                raise ValueError(f"Duplicate coordinates in contour grid {category}")
            grid = np.zeros((GRID_BINS, GRID_BINS), dtype=np.float64)
            grid[i, j] = raw[:, 2]
            # Missing cells in the sparse source tables have zero contour score.
            grid.setflags(write=False)
            results[category] = grid
    return results


def contour_at(category: Category, phi: float, psi: float) -> float:
    """Bilinear periodic interpolation of percentile scores at radian angles."""
    if not isfinite(phi) or not isfinite(psi):
        raise ValueError("Contour lookup requires finite phi and psi")
    x, y = (
        (degrees(wrap_angle(value)) - GRID_FIRST_CENTER_DEG) / GRID_STEP_DEG for value in (phi, psi)
    )
    left, lower = floor(x), floor(y)
    dx, dy = x - left, y - lower
    grid = _tables()[category]
    a, b, c, d = (
        grid[i % GRID_BINS, j % GRID_BINS]
        for i, j in ((left, lower), (left + 1, lower), (left, lower + 1), (left + 1, lower + 1))
    )
    return float((1 - dy) * ((1 - dx) * a + dx * b) + dy * ((1 - dx) * c + dx * d))


def classify(category: Category, score: float) -> ContourRegion:
    """Apply the published MolProbity category-specific percentile cutoffs."""
    if not 0 <= score <= 1:
        raise ValueError("A contour score must be within [0, 1]")
    if score >= FAVORED_CONTOUR:
        return ContourRegion.FAVORED
    return ContourRegion.ALLOWED if score >= _allowed_cutoff(category) else ContourRegion.OUTLIER


def _allowed_cutoff(category: Category) -> float:
    return {Category.GENERAL: 0.0005, Category.CISPRO: 0.002}.get(category, 0.001)


def contour_outliers(
    category: Category, phi: NDArray[np.float64], psi: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Check a batch of matched torsions using the same periodic contour as classify."""
    x, y = (
        (np.rad2deg((value + pi) % (2 * pi) - pi) - GRID_FIRST_CENTER_DEG) / GRID_STEP_DEG
        for value in (phi, psi)
    )
    i, j = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    dx, dy = x - i, y - j
    grid = _tables()[category]
    scores = (
        (1 - dx) * (1 - dy) * grid[i % GRID_BINS, j % GRID_BINS]
        + dx * (1 - dy) * grid[(i + 1) % GRID_BINS, j % GRID_BINS]
        + (1 - dx) * dy * grid[i % GRID_BINS, (j + 1) % GRID_BINS]
        + dx * dy * grid[(i + 1) % GRID_BINS, (j + 1) % GRID_BINS]
    )
    return scores < _allowed_cutoff(category)


def observe(model: BackboneModel) -> tuple[Observation | None, ...]:
    return observe_torsions(model.sequence, model.torsions)


def observe_torsions(sequence: str, torsions: Torsions) -> tuple[Observation | None, ...]:
    observations = []
    for index, (phi, psi, omega) in enumerate(
        zip(torsions.phi, torsions.psi, torsions.omega, strict=True)
    ):
        category = category_for(sequence, index, omega)
        if category is None or phi is None or psi is None:
            observations.append(None)
        else:
            score = contour_at(category, phi, psi)
            observations.append(Observation(category, score, classify(category, score)))
    return tuple(observations)


@cache
def _favored_centers(category: Category) -> NDArray[np.intp]:
    centers = np.argwhere(_tables()[category] >= FAVORED_CONTOUR)
    if len(centers) == 0:
        raise ValueError(f"No favored grid centers for {category}")
    return centers


def sample_favored(category: Category, rng: np.random.Generator) -> tuple[float, float]:
    """Draw uniformly among favored grid centers, a contour-restricted proposal."""
    centers = _favored_centers(category)
    i, j = centers[rng.integers(len(centers))]
    return (
        radians(GRID_FIRST_CENTER_DEG + GRID_STEP_DEG * i),
        radians(GRID_FIRST_CENTER_DEG + GRID_STEP_DEG * j),
    )
