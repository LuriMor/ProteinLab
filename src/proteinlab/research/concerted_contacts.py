"""Linearized torsion directions for approaching multiple Cα contacts."""

from dataclasses import replace

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.geometry import BackboneModel, build_backbone
from proteinlab.research.packable_selection import _fixed_pairs, _template_coordinates


def _distance_rows(xyz, left, right, axes, origins, moving):
    separation = xyz[left] - xyz[right]
    distances = np.linalg.norm(separation, axis=1)
    unit = np.divide(
        separation, distances[:, None], out=np.zeros_like(separation), where=distances[:, None] > 0
    )
    first, second = moving[left], moving[right]
    lever = np.where(first[..., None], xyz[left, None] - origins, xyz[right, None] - origins)
    slope = np.einsum("pd,pqd->pq", unit, np.cross(axes[None], lever))
    return distances, slope * (first.astype(int) - second.astype(int))


class ContactGeometry:
    """Hold omega and proline phi fixed and vary sites between nominated endpoints."""

    def __init__(self, sequence, pairs):
        self.sequence = sequence
        self.pairs = np.asarray(pairs, dtype=np.intp)
        if (
            self.pairs.ndim != 2
            or self.pairs.shape[1] != 2
            or len(self.pairs) == 0
            or np.any(self.pairs[:, 0] < 0)
            or np.any(self.pairs[:, 0] >= self.pairs[:, 1])
            or np.any(self.pairs[:, 1] >= len(sequence))
        ):
            raise ValueError("Expected in-range ordered Cα pairs")
        spans = {i for left, right in self.pairs for i in range(left, right)}
        self.sites = tuple(
            (kind, i)
            for i in sorted(spans)
            for kind in ("phi", "psi")
            if kind == "psi" or (i and sequence[i] != "P")
        )
        self._indices = np.array([i for _, i in self.sites])
        self._phi = np.array([kind == "phi" for kind, _ in self.sites])
        self._moving_ca = np.arange(len(sequence))[:, None] > self._indices
        atoms = atomic_sites(sequence)
        atom_residue = np.array([atom.residue_index for atom in atoms])[:, None]
        atom_names = [atom.name for atom in atoms]
        same_phi = np.isin(atom_names, ("C", "O", "CB", "OXT"))[:, None]
        same_psi = np.isin(atom_names, ("O", "OXT"))[:, None]
        same_atom = np.where(self._phi[None], same_phi, same_psi)
        self._moving_fixed = (atom_residue > self._indices) | (
            (atom_residue == self._indices) & same_atom
        )
        self._left, self._right, self._limits = _fixed_pairs(sequence, include_terminal_oxygen=True)

    def build(self, model: BackboneModel, delta: np.ndarray) -> BackboneModel:
        phi, psi = list(model.torsions.phi), list(model.torsions.psi)
        for (kind, i), step in zip(self.sites, delta, strict=True):
            angles = phi if kind == "phi" else psi
            angles[i] += float(step)
        torsions = replace(model.torsions, phi=tuple(phi), psi=tuple(psi))
        return build_backbone(
            self.sequence, torsions, trans_omega_limit_degrees=model.trans_omega_limit_degrees
        )

    def _axes(self, model):
        if model.sequence != self.sequence or model.geometry_library is not None:
            raise ValueError("Contact directions require matching fixed-valence geometry")
        n, ca, c = np.moveaxis(model.coordinates[self._indices, :3], 1, 0)
        origins = np.where(self._phi[:, None], ca, c)
        axes = np.where(self._phi[:, None], ca - n, c - ca)
        return axes / np.linalg.norm(axes, axis=1)[:, None], origins

    def contacts(self, model: BackboneModel):
        axes, origins = self._axes(model)
        return _distance_rows(
            model.coordinates[:, 1], *self.pairs.T, axes, origins, self._moving_ca
        )

    def fixed_clearance(self, coordinates):
        distances = np.linalg.norm(coordinates[self._left] - coordinates[self._right], axis=1)
        return distances - self._limits

    def nearby(self, model: BackboneModel, coordinates, clearance, *, reach):
        axes, origins = self._axes(model)
        active = clearance < reach
        _, jacobian = _distance_rows(
            coordinates, self._left[active], self._right[active], axes, origins, self._moving_fixed
        )
        return clearance[active], jacobian

    def fixed_geometry(self, model: BackboneModel):
        coordinates = _template_coordinates(model)
        return coordinates, self.fixed_clearance(coordinates)


def contact_step(jacobian, excess, *, trust, single=False):
    """Damped minimum-norm step with a per-site angular bound (radians)."""
    target = -np.clip(excess, 0.0, 1.0)
    if single:
        gradient = jacobian.T @ target
        index = np.argmax(np.abs(gradient))
        column = jacobian[:, index]
        step = np.zeros(jacobian.shape[1])
        step[index] = gradient[index] / (column @ column + 1.0)
    else:
        normal = jacobian @ jacobian.T + np.eye(len(jacobian))
        step = jacobian.T @ np.linalg.solve(normal, target)
    return limit_step(step, trust)


def limit_step(step, trust):
    magnitude = np.max(np.abs(step))
    return step * min(1.0, trust / magnitude) if magnitude else step


def project_clearance(step, clearance, jacobian, *, trust, sweeps=4):
    """Project toward linearized halfspaces; the full rebuild must certify clearance."""
    result = step.copy()
    norms = np.sum(jacobian * jacobian, axis=1)
    active = np.flatnonzero(norms > 0.0)
    floor = -np.maximum(clearance, 0.0) * 0.5
    for _ in range(sweeps):
        for i in active:
            change = floor[i] - jacobian[i] @ result
            if change > 0.0:
                result += change / norms[i] * jacobian[i]
    return limit_step(result, trust)
