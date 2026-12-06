"""Bounded sequence-local ABEG score from frozen empirical fragment placements."""

import json
from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite, pi, radians, remainder

import numpy as np

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.fragment_library import FragmentLibrary, fragment_placements
from proteinlab.engine.geometry import Torsions
from proteinlab.engine.ramachandran import Category, category_for

STATES = ("A", "B", "E", "G")
DONOR_MIXTURE = 0.25
STATE_INDEX = {state: index for index, state in enumerate(STATES)}


def torsion_basin(phi: float, psi: float, omega: float = pi) -> str | None:
    """Assign the trans ABEG Ramachandran basin, with cis outside this prior."""
    if not all(isfinite(angle) for angle in (phi, psi, omega)):
        raise ValueError("Basin assignment requires finite radians")
    if abs(remainder(omega, 2 * pi)) < pi / 2:
        return None
    p, q = remainder(phi, 2 * pi), remainder(psi, 2 * pi)
    if p == pi:
        p = -pi
    if p < 0:
        return "A" if radians(-75) <= q < radians(50) else "B"
    return "G" if radians(-100) <= q < radians(100) else "E"


@dataclass(frozen=True, slots=True)
class LocalSite:
    background: tuple[float, ...]
    probabilities: tuple[float, ...]
    contributing_donors: int


@dataclass(frozen=True, slots=True)
class LocalConformationPrior:
    sequence: str
    fragment_source_sha256: str
    sites: tuple[LocalSite | None, ...]

    def site_cost(
        self, index: int, phi: float | None, psi: float | None, omega: float | None = pi
    ) -> float:
        """Return a bounded reduced-score correction at one zero-based completed site."""
        if not 0 <= index < len(self.sites):
            raise IndexError("Basin prior residue index is out of range")
        profile = self.sites[index]
        if profile is None or phi is None or psi is None or omega is None:
            return 0.0
        basin = torsion_basin(phi, psi, omega)
        if basin is None:
            return 0.0
        state = STATE_INDEX[basin]
        return profile.background[state] - profile.probabilities[state]

    def score(self, torsions: Torsions) -> float:
        """Accumulate corrections over the defined trans sites of a sequence."""
        if any(len(v) != len(self.sequence) for v in (torsions.phi, torsions.psi, torsions.omega)):
            raise ValueError("Basin prior torsions must match the inferred sequence length")
        return fsum(
            self.site_cost(i, phi, psi, omega)
            for i, (phi, psi, omega) in enumerate(
                zip(torsions.phi, torsions.psi, torsions.omega, strict=True)
            )
        )


def _basin_masses(category: Category) -> tuple[float, ...]:
    table = score_data().rama_probabilities[category.value]
    edges = np.linspace(-180.0, 180.0, len(table) + 1)

    def overlap(lower, upper):
        return np.maximum(
            0.0, np.minimum(edges[1:], upper) - np.maximum(edges[:-1], lower)
        ) / np.diff(edges)

    # Fractional cells use a uniform density within each published angle bin.
    negative = overlap(-180, 0)
    alpha = overlap(-75, 50)
    left_alpha = overlap(-100, 100)
    rectangular = (
        (negative, alpha),
        (negative, 1 - alpha),
        (1 - negative, 1 - left_alpha),
        (1 - negative, left_alpha),
    )
    masses = [
        float(np.sum(table * first[:, None] * second[None, :])) for first, second in rectangular
    ]
    total = fsum(masses)
    return tuple(mass / total for mass in masses)


def infer_local_prior(sequence: str, library: FragmentLibrary) -> LocalConformationPrior:
    """Infer sequence-local votes using only the existing deterministic fragment placements."""
    sequence = normalize_sequence(sequence)
    placements = fragment_placements(sequence, library)
    unique_sources = {}
    votes = [defaultdict(dict) for _ in sequence]
    for placement in placements:
        fragment = library.fragments[placement.fragment_index]
        if placement.fragment_index not in unique_sources:
            provenance = json.loads(fragment.provenance_json)
            donor, chain, model, first, last = (
                provenance.get(name)
                for name in ("pdb_id", "chain", "model", "residue_start", "residue_end")
            )
            if (
                not isinstance(donor, str)
                or not donor
                or not isinstance(chain, str)
                or not chain
                or type(model) is not int
                or model < 1
                or type(first) is not int
                or type(last) is not int
                or last - first + 1 != len(fragment.sequence)
            ):
                raise ValueError("Basin prior requires exact donor fragment residue provenance")
            states = tuple(
                torsion_basin(*angles)
                for angles in zip(
                    fragment.phi_radians, fragment.psi_radians, fragment.omega_radians, strict=True
                )
            )
            unique_sources[placement.fragment_index] = donor.upper(), chain, model, first, states
        donor, chain, model, first, states = unique_sources[placement.fragment_index]
        for offset, state in enumerate(states):
            if state is not None:
                observations = votes[placement.start + offset][donor]
                site = (chain, model, first + offset)
                if observations.setdefault(site, state) != state:
                    raise ValueError("Overlapping donor observations disagree on a basin")

    categories = [category_for(sequence, i, pi) for i in range(len(sequence))]
    backgrounds = {kind: _basin_masses(kind) for kind in set(categories) if kind is not None}
    profiles = []
    for category, donors in zip(categories, votes, strict=True):
        if category is None:
            profiles.append(None)
        elif not donors:
            q = backgrounds[category]
            profiles.append(LocalSite(q, q, 0))
        else:
            q = backgrounds[category]
            distribution = tuple(
                fsum(
                    sum(item == state for item in sites.values()) / len(sites)
                    for sites in donors.values()
                )
                / len(donors)
                for state in STATES
            )
            p = tuple(
                (1 - DONOR_MIXTURE) * b + DONOR_MIXTURE * v
                for b, v in zip(q, distribution, strict=True)
            )
            profiles.append(LocalSite(q, p, len(donors)))
    return LocalConformationPrior(sequence, library.source_sha256, tuple(profiles))
