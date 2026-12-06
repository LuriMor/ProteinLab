"""Parallel prefix reconstruction of the fixed-trans ProteinLab backbone."""

from math import pi
from types import ModuleType

import numpy as np

from proteinlab.engine.casp.coordinates import BatchBackbone


def _multiply(xp, left, right):
    # The matrices have three rows and columns. Broadcasting on CUDA avoids
    # requiring a separate cuBLAS install for these small fixed products.
    if xp is np:
        return left @ right
    return (left[..., :, :, None] * right[..., None, :, :]).sum(axis=-2)


def _transform(xp, rotation, points):
    return _multiply(xp, rotation, points[..., None])[..., 0]


def _compose(xp, rotation, translation, next_rotation, next_translation):
    return (
        _multiply(xp, rotation, next_rotation),
        _transform(xp, rotation, next_translation) + translation,
    )


def _prefix_products(xp, rotations, translations):
    """Inclusive affine prefix scan with linear work and logarithmic depth."""
    length = rotations.shape[1]
    if length < 2:
        return rotations, translations
    pairs = length // 2
    parents_r = rotations[:, ::2].copy()
    parents_t = translations[:, ::2].copy()
    parents_r[:, :pairs], parents_t[:, :pairs] = _compose(
        xp,
        rotations[:, : 2 * pairs : 2],
        translations[:, : 2 * pairs : 2],
        rotations[:, 1::2],
        translations[:, 1::2],
    )
    prefix_r, prefix_t = _prefix_products(xp, parents_r, parents_t)
    all_r, all_t = xp.empty_like(rotations), xp.empty_like(translations)
    all_r[:, 0], all_t[:, 0] = rotations[:, 0], translations[:, 0]
    all_r[:, 1::2], all_t[:, 1::2] = prefix_r[:, :pairs], prefix_t[:, :pairs]
    even_count = (length - 1) // 2
    if even_count:
        all_r[:, 2::2], all_t[:, 2::2] = _compose(
            xp,
            prefix_r[:, :even_count],
            prefix_t[:, :even_count],
            rotations[:, 2::2],
            translations[:, 2::2],
        )
    return all_r, all_t


class ParallelBackbone(BatchBackbone):
    """Construct batched coordinates with NumPy or leave the arrays resident in CuPy."""

    def __init__(self, sequence: str, array_module: ModuleType = np) -> None:
        super().__init__(sequence)
        self._xp = xp = array_module
        initial = self.first
        along = initial[2] - initial[1]
        along /= np.linalg.norm(along)
        normal = np.cross(initial[1] - initial[0], along)
        normal /= np.linalg.norm(normal)
        self._frame = xp.asarray(np.column_stack((along, np.cross(normal, along), normal)))
        self._anchors = xp.asarray(initial)
        links = np.asarray(self.links, dtype=np.float64).reshape(-1, 2)
        lengths = np.linalg.norm(links, axis=1)
        self._longitudinal = xp.asarray(links[:, 0])
        self._radial = xp.asarray(links[:, 1])
        self._direction_x = xp.asarray(links[:, 0] / lengths)
        self._direction_r = xp.asarray(links[:, 1] / lengths)
        self._oxygen_long = xp.asarray(self.oxygen_long[..., 0])
        self._oxygen_radial = xp.asarray(self.oxygen_radial[..., 0])
        self._proxies = xp.asarray(self.proxies)

    def coordinates(self, angles: np.ndarray):
        xp = self._xp
        angles = xp.asarray(angles, dtype=np.float64)
        batch, size, _ = angles.shape
        xyz = xp.empty((batch, size, 4, 3), dtype=np.float64)
        xyz[:, 0, :3] = self._anchors
        frames = xp.empty((batch, size, 3, 3), dtype=np.float64)
        frames[:, 0] = self._frame
        if size > 1:
            # Link order is C(i)-N(i+1), N-Cα and Cα-C. Omega is fixed to trans.
            phase = xp.empty((batch, size - 1, 3), dtype=np.float64)
            phase[..., 0] = angles[:, :-1, 1]
            phase[..., 1] = pi
            phase[..., 2] = angles[:, 1:, 0]
            phase = phase.reshape(batch, 3 * (size - 1))
            cosine, sine = xp.cos(phase), xp.sin(phase)
            rotation = xp.empty((*phase.shape, 3, 3), dtype=np.float64)
            rotation[..., 0, 0] = self._direction_x
            rotation[..., 0, 1] = -self._direction_r
            rotation[..., 0, 2] = 0
            rotation[..., 1, 0] = self._direction_r * cosine
            rotation[..., 1, 1] = self._direction_x * cosine
            rotation[..., 1, 2] = -sine
            rotation[..., 2, 0] = self._direction_r * sine
            rotation[..., 2, 1] = self._direction_x * sine
            rotation[..., 2, 2] = cosine
            translation = xp.empty((*phase.shape, 3), dtype=np.float64)
            translation[..., 0] = self._longitudinal
            translation[..., 1] = self._radial * cosine
            translation[..., 2] = self._radial * sine

            prefix_r, prefix_t = _prefix_products(xp, rotation, translation)
            world = _transform(xp, self._frame, prefix_t) + self._anchors[2]
            xyz[:, 1:, :3] = world.reshape(batch, size - 1, 3, 3)
            frames[:, 1:] = _multiply(xp, self._frame, prefix_r[:, 2::3])

        oxygen_phase = angles[:, :, 1] + pi
        oxygen_phase[:, -1] = self.terminal_oxygen
        oxygen_local = xp.empty((batch, size, 3), dtype=np.float64)
        oxygen_local[..., 0] = self._oxygen_long
        oxygen_local[..., 1] = self._oxygen_radial * xp.cos(oxygen_phase)
        oxygen_local[..., 2] = self._oxygen_radial * xp.sin(oxygen_phase)
        xyz[:, :, 3] = xyz[:, :, 2] + _transform(xp, frames, oxygen_local)
        centers = xyz[:, :, 1] + _transform(xp, frames, self._proxies)
        return xyz, centers
