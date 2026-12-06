"""Bounded Cα upper-distance restraints for a frozen contact hypothesis."""

from math import isfinite

import numpy as np


class ContactRestraints:
    def __init__(
        self,
        pairs: tuple[tuple[int, int], ...],
        *,
        size: int,
        cutoff: float,
        width: float,
        weight: float,
    ):
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError("Contact pairs must be nonempty and unique")
        if any(not 0 <= left < right < size for left, right in pairs):
            raise ValueError("Expected ordered, in-range contact indices")
        if not all(isfinite(value) and value > 0 for value in (cutoff, width, weight)):
            raise ValueError("Contact cutoff, width and weight must be finite and positive")
        self._left, self._right = np.asarray(pairs, dtype=np.intp).T
        self._cutoff = cutoff
        self._width = width
        self.weight = weight

    def penalty(self, ca: np.ndarray) -> float:
        distances = np.linalg.norm(ca[self._left] - ca[self._right], axis=1)
        excess = np.maximum(distances - self._cutoff, 0) / self._width
        squared = np.square(excess)
        return float(np.mean(squared / (1.0 + squared)))
