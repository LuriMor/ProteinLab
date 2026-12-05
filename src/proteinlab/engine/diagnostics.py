"""Descriptive geometry of saved backbone coordinates, independent of search."""

from dataclasses import dataclass

import numpy as np

from proteinlab.engine.energy import (
    FloatArray,
    dssp_backbone_geometry,
    dssp_candidate_pairs,
    solvent_accessible_areas,
)
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.geometry import BACKBONE_ELEMENTS, _frame

METHOD_VERSION = "backbone-export-analysis-v1"
CONTACT_CUTOFF_ANGSTROM = 8.0
MIN_SEQUENCE_SEPARATION = 2


@dataclass(frozen=True, slots=True)
class BackboneContact:
    first_index: int
    second_index: int
    distance_angstrom: float


@dataclass(frozen=True, slots=True)
class BackboneHydrogenBond:
    donor_index: int
    acceptor_index: int
    oxygen_nitrogen_angstrom: float
    oxygen_hydrogen_angstrom: float
    energy_kcal_mol: float


def alpha_carbon_radius_of_gyration(alpha_carbons: FloatArray) -> float:
    """Root-mean-square Cα distance from the unweighted Cα centroid in Å."""
    centered = alpha_carbons - alpha_carbons.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))


def alpha_carbon_contacts(alpha_carbons: FloatArray) -> tuple[BackboneContact, ...]:
    """Strictly below 8 Å, with one row per unordered nonadjacent pair."""
    first, second = np.triu_indices(len(alpha_carbons), MIN_SEQUENCE_SEPARATION)
    distances = np.linalg.norm(alpha_carbons[first] - alpha_carbons[second], axis=1)
    contact = distances < CONTACT_CUTOFF_ANGSTROM
    return tuple(
        BackboneContact(int(i), int(j), float(distance))
        for i, j, distance in zip(first[contact], second[contact], distances[contact], strict=True)
    )


def backbone_exposure(coordinates: FloatArray) -> FloatArray:
    """Sum accessible N, CA, C and O surface area by residue, in Å²."""
    parameters, _ = score_parameters()
    radii = np.tile(
        [parameters["bondi_radii_angstrom"][element] for element in BACKBONE_ELEMENTS],
        len(coordinates),
    )
    atom_areas = solvent_accessible_areas(
        coordinates.reshape(-1, 3),
        radii,
        _frame(*coordinates[0, :3]),
        probe=parameters["sasa_probe_angstrom"],
        points=parameters["sasa_sphere_points"],
    )
    return atom_areas.reshape(-1, 4).sum(axis=1)


def backbone_hydrogen_bonds(
    sequence: str, coordinates: FloatArray
) -> tuple[BackboneHydrogenBond, ...]:
    """Describe the model's selected backbone hydrogen-bond proxies."""
    parameters, _ = score_parameters()
    pairs = dssp_backbone_geometry(coordinates, *dssp_candidate_pairs(sequence))
    candidates = np.flatnonzero(pairs.energies < parameters["hbond_cutoff_kcal_per_mole"])
    # Within each donor use the strongest pair energies first, then break ties by residue.
    order = np.lexsort(
        (pairs.acceptors[candidates], pairs.energies[candidates], pairs.donors[candidates])
    )
    selected = []
    counts = np.zeros(len(sequence), dtype=np.intp)
    for i in candidates[order]:
        donor = pairs.donors[i]
        if counts[donor] >= parameters["hbond_acceptors_per_donor"]:
            continue
        counts[donor] += 1
        selected.append(
            BackboneHydrogenBond(
                int(donor),
                int(pairs.acceptors[i]),
                float(pairs.oxygen_nitrogen[i]),
                float(pairs.oxygen_hydrogen[i]),
                float(pairs.energies[i]),
            )
        )
    return tuple(selected)
