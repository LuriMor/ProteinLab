"""Batch the existing fixed-geometry peptide construction across trajectories."""

from math import cos, pi, radians, sin

import numpy as np

from proteinlab.engine.geometry import (
    Torsions,
    _template_proxies,
    backbone_parameters,
    build_backbone,
)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.sqrt(np.sum(vectors * vectors, axis=-1, keepdims=True))


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    ax, ay, az = np.moveaxis(first, -1, 0)
    bx, by, bz = np.moveaxis(second, -1, 0)
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), axis=-1)


def _extend(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    longitudinal: np.ndarray,
    radial: np.ndarray,
    phase: np.ndarray,
) -> np.ndarray:
    axis = _unit(c - b)
    normal = _unit(_cross(b - a, axis))
    transverse = np.cos(phase) * _cross(normal, axis) + np.sin(phase) * normal
    return c + longitudinal * axis + radial * transverse


class BatchBackbone:
    """Build [batch, residue, atom, axis] Cartesian arrays from trans phi/psi."""

    def __init__(self, sequence: str) -> None:
        self.sequence = sequence
        params = [backbone_parameters(code) for code in sequence]
        first = params[0]
        self.first = np.array(
            [
                (0, 0, 0),
                (first.n_ca, 0, 0),
                (
                    first.n_ca - first.ca_c * cos(radians(first.n_ca_c_deg)),
                    first.ca_c * sin(radians(first.n_ca_c_deg)),
                    0,
                ),
            ]
        )
        self.links = tuple(
            tuple(
                (-length * cos(radians(angle)), length * sin(radians(angle)))
                for length, angle in (
                    (p.peptide_c_n, p.ca_c_n_deg),
                    (p.n_ca, p.c_n_ca_deg),
                    (p.ca_c, p.n_ca_c_deg),
                )
            )
            for p in params[1:]
        )
        self.oxygen_long, self.oxygen_radial = (
            np.array(values)[None, :, None]
            for values in zip(
                *(
                    (
                        -p.c_o * cos(radians(p.ca_c_o_deg)),
                        p.c_o * sin(radians(p.ca_c_o_deg)),
                    )
                    for p in params
                ),
                strict=True,
            )
        )
        self.terminal_oxygen = radians(params[-1].terminal_oxygen_deg)
        self.proxies = np.array(
            [(0.0, 0.0, 0.0) if code == "G" else _template_proxies(code)[0] for code in sequence]
        )
        self.extended = np.column_stack(
            (
                [radians(p.initial_phi_deg) for p in params],
                [*(radians(p.initial_psi_deg) for p in params[1:]), 0.0],
            )
        )
        self.extended[0, 0] = 0.0

    def coordinates(self, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.empty((len(angles), len(self.sequence), 4, 3), dtype=np.float64)
        xyz[:, 0, :3] = self.first
        for i, (peptide, alpha, carbon) in enumerate(self.links, start=1):
            n, ca, c = (xyz[:, i - 1, j] for j in range(3))
            next_n = _extend(n, ca, c, *peptide, angles[:, i - 1, 1:2])
            next_ca = _extend(ca, c, next_n, *alpha, pi)
            next_c = _extend(c, next_n, next_ca, *carbon, angles[:, i, :1])
            xyz[:, i, :3] = np.stack((next_n, next_ca, next_c), axis=1)
        n, ca, c = (xyz[:, :, j] for j in range(3))
        oxygen_phase = angles[:, :, 1:2] + pi
        oxygen_phase[:, -1] = self.terminal_oxygen
        xyz[:, :, 3] = _extend(
            n,
            ca,
            c,
            self.oxygen_long,
            self.oxygen_radial,
            oxygen_phase,
        )
        along = _unit(c - ca)
        normal = _unit(_cross(along, n - ca))
        basis = np.stack((along, _cross(normal, along), normal), axis=-1)
        centers = ca + np.einsum("bnij,nj->bni", basis, self.proxies)
        return xyz, centers

    def model(self, angles: np.ndarray):
        size = len(self.sequence)
        return build_backbone(
            self.sequence,
            Torsions(
                (None, *(float(value) for value in angles[1:, 0])),
                (*(float(value) for value in angles[:-1, 1]), None),
                (None, *((pi,) * (size - 1))),
            ),
        )
