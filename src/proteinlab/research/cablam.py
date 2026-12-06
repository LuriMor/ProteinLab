"""CaBLAM peptide contours for contiguous N/Cα/C/O backbone arrays."""

from functools import cache
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np

OUTLIER_CUTOFF = 0.01
DISFAVORED_CUTOFF = 0.05
PEPTIDE_LINK_LIMIT_ANGSTROM = 2.0
GRID_SIZE = 120
GRID_SPACING = 3.0
CATEGORIES = {
    "general": "a2606374b6c13de73153da2dbb7d4b48b902f1ed41dfdc8b8bd340010b08e47f",
    "gly": "4ea3915f7172993deb421503984ec5465cd6fd181151a6739bd88b0dafb67908",
    "transpro": "8a921e9071fb7378f34a56fd582308bda7925d589823d74cfb61e65807587b8d",
    "cispro": "f268f9c1cf8965bdbbe6500746fd6e0df04d1e61b3bed1d35aed7a86bee3eb63",
}


@cache
def load_peptide_contours(directory: Path) -> dict[str, np.ndarray]:
    """Load checksum-pinned Richardson Lab points stored as periodic cell centers."""
    contours = {}
    for category, fingerprint in CATEGORIES.items():
        path = directory / f"cablam.8000.expected.{category}.stat"
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != fingerprint:
            raise ValueError(f"Unexpected CaBLAM contour checksum for {path}")
        rows = np.loadtxt(BytesIO(payload))
        grid = np.zeros((GRID_SIZE,) * 3, dtype=np.float32)
        indices = ((rows[:, :3] + 180.0) / GRID_SPACING - 0.5).astype(np.intp)
        grid[tuple(indices.T)] = rows[:, 3]
        grid.setflags(write=False)
        contours[category] = grid
    return contours


def _dot(left, right):
    return np.einsum("...i,...i->...", left, right)


def _project(origin, endpoint, point):
    line = endpoint - origin
    length_squared = _dot(line, line)
    signed_fraction = np.divide(
        _dot(point - origin, line),
        length_squared,
        out=np.full_like(length_squared, np.nan),
        where=length_squared > 1e-24,
    )
    return origin + signed_fraction[..., None] * line


def _dihedral(a, b, c, d):
    left = a - _project(b, c, a)
    right = d - _project(b, c, d)
    axis = c - b
    length = np.linalg.norm(axis, axis=-1)
    sine = _dot(np.cross(axis, left), right)
    cosine = _dot(left, right) * length
    return np.where(
        (_dot(left, left) > 1e-24) & (_dot(right, right) > 1e-24),
        np.degrees(np.arctan2(sine, cosine)),
        np.nan,
    )


def peptide_angles(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (μ-in, μ-out, ν) plus incoming ω for the n-4 central residues."""
    if positions.ndim < 3 or positions.shape[-2:] != (4, 3) or positions.shape[-3] < 5:
        raise ValueError("CaBLAM expects at least five N/Cα/C/O residues")
    n, ca, c, o = np.moveaxis(positions, -2, 0)
    mu = _dihedral(ca[..., :-3, :], ca[..., 1:-2, :], ca[..., 2:-1, :], ca[..., 3:, :])
    previous, center, following = ca[..., 1:-3, :], ca[..., 2:-2, :], ca[..., 3:-1, :]
    left_o, right_o = o[..., 1:-3, :], o[..., 2:-2, :]
    nu = _dihedral(
        left_o, _project(previous, center, left_o), _project(center, following, right_o), right_o
    )
    omega = _dihedral(previous, c[..., 1:-3, :], n[..., 2:-2, :], center)
    return np.stack((mu[..., :-1], mu[..., 1:], nu), axis=-1), omega


def interpolate_contour(grid: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Interpolate percentiles trilinearly across the periodic 3° grid."""
    points = ((angles + 180.0) % 360.0) / GRID_SPACING - 0.5
    base = np.floor(points).astype(np.intp)
    fraction = points - base
    values = np.zeros(angles.shape[:-1])
    for corner in product((0, 1), repeat=3):
        index = (base + corner) % GRID_SIZE
        weight = np.prod(np.where(corner, fraction, 1.0 - fraction), axis=-1)
        values += weight * grid[tuple(np.moveaxis(index, -1, 0))]
    return values


def peptide_percentiles(sequence: str, positions: np.ndarray, contours) -> np.ndarray:
    """Score contiguous interior residues. Missing geometry or broken links return NaN."""
    if len(sequence) != positions.shape[-3]:
        raise ValueError("CaBLAM requires one amino acid identity per residue")
    angles, omega = peptide_angles(positions)
    links = np.linalg.norm(positions[..., :-1, 2, :] - positions[..., 1:, 0, :], axis=-1)
    continuous = np.lib.stride_tricks.sliding_window_view(
        links <= PEPTIDE_LINK_LIMIT_ANGSTROM, 4, axis=-1
    )
    valid = continuous.all(axis=-1) & np.all(np.isfinite(angles), axis=-1) & np.isfinite(omega)
    central = np.asarray(tuple(sequence[2:-2]))
    gly, pro = central == "G", central == "P"
    cis = np.abs(omega) < 90.0
    category_masks = {
        "general": ~(gly | pro),
        "gly": gly,
        "transpro": pro & ~cis,
        "cispro": pro & cis,
    }
    result = np.full(omega.shape, np.nan)
    for category, sites in category_masks.items():
        mask = valid & sites
        result[mask] = interpolate_contour(contours[category], angles[mask])
    return result
