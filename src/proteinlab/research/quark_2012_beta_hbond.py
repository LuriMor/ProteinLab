"""Single-bond β geometry penalty from Table I and Eq. (5) of QUARK 2012."""

from math import atan2, degrees
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

BetaOrientation = Literal["parallel", "antiparallel"]

# Xu and Zhang (2012), doi:10.1002/prot.24065. The feature order is
# O···H distance in ångströms, C–O–H angle and O–H–N angle in degrees.
_BETA_REFERENCE = {
    "parallel": ((2.00, 155.0, 164.0), (0.30, 11.77, 11.29)),
    "antiparallel": ((2.00, 151.0, 163.0), (0.26, 12.38, 11.02)),
}


def _angle_degrees(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return degrees(atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b)))


def quark_2012_beta_hbond_energy(cohn_angstrom: ArrayLike, orientation: BetaOrientation) -> float:
    """Return the unweighted, dimensionless Eq. (5) penalty for one β bond.

    Coordinates are in ångströms, ordered as acceptor C, acceptor O, donor H,
    donor N. The caller supplies the hydrogen and the known strand orientation.
    T3 and T4 use three features. Chain-wide hydrogen-bond assignment and
    aggregation are outside this single-bond calculation.
    """
    if orientation not in _BETA_REFERENCE:
        raise ValueError("Expected a parallel or antiparallel β orientation")

    coordinates = np.asarray(cohn_angstrom)
    if (
        coordinates.shape != (4, 3)
        or coordinates.dtype.kind not in "fiu"
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Expected four finite real C, O, H, N coordinates")

    carbon, oxygen, hydrogen, nitrogen = coordinates.astype(np.float64, copy=False)
    vectors = np.array([carbon - oxygen, hydrogen - oxygen, nitrogen - hydrogen])
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths == 0.0):
        raise ValueError("The C–O, O···H and H–N vectors must have finite positive lengths")

    oc, oh, hn = vectors / lengths[:, None]
    features = np.array([lengths[1], _angle_degrees(oc, oh), _angle_degrees(-oh, hn)])
    mean, deviation = _BETA_REFERENCE[orientation]
    standardized = (features - mean) / deviation
    return 0.5 * float(standardized @ standardized)
