"""Pure six-term score for the backbone-plus-template-centroid model."""

from dataclasses import dataclass
from functools import cache
from math import cos, fsum, isfinite, log, pi, radians, sqrt
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from proteinlab.engine.contracts import Contract, Objective, normalize_sequence
from proteinlab.engine.energy_data import ScoreData, score_data, score_parameters
from proteinlab.engine.geometry import BACKBONE_ELEMENTS, BackboneModel, _frame
from proteinlab.engine.ramachandran import Category, category_for
from proteinlab.engine.structure import _geometry_is_valid, validate_model_integrity

FloatArray = NDArray[np.float64]
Weight = Annotated[float, Field(gt=0)]
HydrogenBondModel = Literal["dssp", "directional-dssp-v1"]
TERMS = ("steric", "mj", "electrostatic", "torsion", "hbond", "solvation")
KCAL_TERMS = frozenset({"electrostatic", "hbond", "solvation"})
SCORE_UNITS = "reduced_score"
# The quadratic pair and solvent evaluations are bounded for the local CPU worker.
MAX_SCORE_RESIDUES = 64
RAW_UNITS = {
    "steric": "WCA/epsilon",
    "mj": "RT",
    "electrostatic": "kcal/mol",
    "torsion": "-ln(p/p_max)",
    "hbond": "kcal/mol",
    "solvation": "kcal/mol",
}


class EnergyConfig(Contract):
    """Relative multipliers after conversion to common reduced units."""

    steric: Weight = Field(default=1.0, title="Steric weight")
    mj: Weight = Field(default=1.0, title="Miyazawa–Jernigan contact weight")
    electrostatic: Weight = Field(default=1.0, title="Electrostatic weight")
    torsion: Weight = Field(default=1.0, title="Torsion weight")
    hbond: Weight = Field(default=1.0, title="Hydrogen bond weight")
    solvation: Weight = Field(default=1.0, title="Solvation weight")


@dataclass(frozen=True, slots=True)
class ScoreEvaluation:
    objective: Objective | None
    invalid_reason: str | None = None


@dataclass(frozen=True, slots=True)
class Contact:
    first_index: int
    second_index: int
    distance_angstrom: float
    energy_rt: float


@dataclass(frozen=True, slots=True)
class ElectrostaticConstants:
    debye_length_angstrom: float
    coulomb_kcal_angstrom_per_mole: float
    rt_kcal_per_mole: float


@dataclass(frozen=True, slots=True)
class HydrogenBondGeometry:
    donors: NDArray[np.intp]
    acceptors: NDArray[np.intp]
    oxygen_nitrogen: FloatArray
    oxygen_hydrogen: FloatArray
    energies: FloatArray


def electrostatic_constants(data: ScoreData | None = None) -> ElectrostaticConstants:
    p = (data or score_data()).parameters
    permittivity = p["vacuum_permittivity_farad_per_metre"] * p["water_relative_permittivity"]
    thermal = p["boltzmann_joule_per_kelvin"] * p["temperature_kelvin"]
    charge2 = p["elementary_charge_coulomb"] ** 2
    avogadro = p["avogadro_per_mole"]
    per_kcal = p["joule_per_kcal"]
    ionic_strength_si = 1000 * p["ionic_strength_molar"]
    return ElectrostaticConstants(
        debye_length_angstrom=1e10
        * sqrt(permittivity * thermal / (2 * charge2 * avogadro * ionic_strength_si)),
        coulomb_kcal_angstrom_per_mole=1e10
        * charge2
        * avogadro
        / (4 * pi * permittivity * per_kcal),
        rt_kcal_per_mole=thermal * avogadro / per_kcal,
    )


def wca_repulsion(distance: FloatArray, minimum: FloatArray) -> FloatArray:
    """WCA repulsion in well-depth units with minimum equal to the radius sum."""
    return np.maximum((minimum / distance) ** 6 - 1.0, 0.0) ** 2


def tapered_contact_strength(distance: FloatArray, cutoff: float, half_width: float) -> FloatArray:
    """Cubic switch across a shell centered on the existing MJ contact cutoff."""
    if not isfinite(cutoff) or not isfinite(half_width) or not 0 < half_width < cutoff:
        raise ValueError("A contact taper requires a positive half-width smaller than the cutoff")
    fraction = np.clip((cutoff + half_width - distance) / (2 * half_width), 0.0, 1.0)
    return fraction * fraction * (3.0 - 2.0 * fraction)


def screened_coulomb(
    charge_product: FloatArray, distance: FloatArray, constants: ElectrostaticConstants
) -> FloatArray:
    return (
        constants.coulomb_kcal_angstrom_per_mole
        * charge_product
        * np.exp(-distance / constants.debye_length_angstrom)
        / distance
    )


def dssp_hbond_kcal(
    oxygen_nitrogen: FloatArray,
    carbon_hydrogen: FloatArray,
    oxygen_hydrogen: FloatArray,
    carbon_nitrogen: FloatArray,
    data: ScoreData | None = None,
) -> FloatArray:
    p = data.parameters if data is not None else score_parameters()[0]
    coupling = (
        p["hbond_coulomb_kcal_angstrom_per_mole"]
        * p["hbond_carbonyl_charge_e"]
        * p["hbond_donor_charge_e"]
    )
    return coupling * (
        1.0 / oxygen_nitrogen
        + 1.0 / carbon_hydrogen
        - 1.0 / oxygen_hydrogen
        - 1.0 / carbon_nitrogen
    )


def dssp_candidate_pairs(sequence: str) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    count = len(sequence)
    donor, acceptor = np.indices((count, count))
    can_donate = np.array([i != 0 and code != "P" for i, code in enumerate(sequence)])
    allowed = can_donate[:, None] & (np.abs(donor - acceptor) >= 2)
    return donor[allowed], acceptor[allowed]


def _directional_hbond_mask(
    nitrogen: FloatArray,
    hydrogen: FloatArray,
    oxygen: FloatArray,
    carbon: FloatArray,
    oxygen_nitrogen: FloatArray,
    oxygen_hydrogen: FloatArray,
) -> NDArray[np.bool_]:
    # HBPLUS distance and acceptor-side angle criteria, applied to peptide atoms.
    # Kortemme et al. 2003 report very few H–O distances below 1.6 Å.
    # The donor angle uses the IUPAC 2011 preference for angles above 110°.
    h_to_n = nitrogen - hydrogen
    h_to_o = oxygen - hydrogen
    o_to_c = carbon - oxygen
    donor_dot = np.sum(h_to_n * h_to_o, axis=1)
    donor_limit = cos(radians(110)) * np.linalg.norm(h_to_n, axis=1) * oxygen_hydrogen
    return (
        (oxygen_nitrogen < 3.9)
        & (oxygen_hydrogen >= 1.6)
        & (oxygen_hydrogen < 2.5)
        & (donor_dot < donor_limit)
        & (np.sum((nitrogen - oxygen) * o_to_c, axis=1) < 0)
        & (np.sum(-h_to_o * o_to_c, axis=1) < 0)
    )


def dssp_backbone_geometry(
    coordinates: FloatArray,
    donor_candidates: NDArray[np.intp],
    acceptor_candidates: NDArray[np.intp],
    data: ScoreData | None = None,
    *,
    directional: bool = False,
) -> HydrogenBondGeometry:
    """Distances and capped DSSP pair energies, optionally filtered by geometry."""
    p = data.parameters if data is not None else score_parameters()[0]
    eligible = (
        np.linalg.norm(
            coordinates[donor_candidates, 1] - coordinates[acceptor_candidates, 1], axis=1
        )
        < p["hbond_ca_cutoff_angstrom"]
    )
    donors, acceptors = donor_candidates[eligible], acceptor_candidates[eligible]
    direction = coordinates[donors - 1, 2] - coordinates[donors - 1, 3]
    nitrogen = coordinates[donors, 0]
    hydrogen = (
        nitrogen
        + direction * (p["hbond_virtual_nh_angstrom"] / np.linalg.norm(direction, axis=1))[:, None]
    )
    carbon, oxygen = coordinates[acceptors, 2], coordinates[acceptors, 3]
    distances = tuple(
        np.linalg.norm(first - second, axis=1)
        for first, second in (
            (oxygen, nitrogen),
            (carbon, hydrogen),
            (oxygen, hydrogen),
            (carbon, nitrogen),
        )
    )
    if any(np.any(distance <= 0) for distance in distances):
        raise ValueError("Singular backbone hydrogen-bond geometry")
    scores = np.maximum(dssp_hbond_kcal(*distances, data=data), p["hbond_floor_kcal_per_mole"])
    oxygen_nitrogen, _, oxygen_hydrogen, _ = distances
    if directional:
        selected = _directional_hbond_mask(
            nitrogen, hydrogen, oxygen, carbon, oxygen_nitrogen, oxygen_hydrogen
        )
        return HydrogenBondGeometry(
            donors[selected],
            acceptors[selected],
            oxygen_nitrogen[selected],
            oxygen_hydrogen[selected],
            scores[selected],
        )
    return HydrogenBondGeometry(donors, acceptors, oxygen_nitrogen, oxygen_hydrogen, scores)


def rama_probability(
    category: Category, phi: float, psi: float, data: ScoreData | None = None
) -> float:
    """Periodic bilinear interpolation of normalized angle-bin masses in radians."""
    table = (data or score_data()).rama_probabilities[category.value]
    size = len(table)
    x = (phi + pi) * size / (2 * pi) - 0.5
    y = (psi + pi) * size / (2 * pi) - 0.5
    if type(phi) is float and type(psi) is float and isfinite(x) and isfinite(y):
        x, y = x % size, y % size
    else:
        # Preserve NumPy promotion and error handling for other input types and nonfinite values.
        x, y = np.remainder([x, y], size)
    i, j = int(x) % size, int(y) % size
    dx, dy = x % 1, y % 1
    return float(
        (1 - dx) * (1 - dy) * table[i, j]
        + dx * (1 - dy) * table[(i + 1) % size, j]
        + (1 - dx) * dy * table[i, (j + 1) % size]
        + dx * dy * table[(i + 1) % size, (j + 1) % size]
    )


@cache
def _sphere_points(count: int) -> FloatArray:
    rings = np.arange(count, dtype=np.float64)
    z = 1 - (2 * rings + 1) / count
    radial = np.sqrt(1 - z * z)
    azimuth = rings * pi * (3 - sqrt(5))
    return np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), z))


def _squared_distances(first: FloatArray, second: FloatArray) -> FloatArray:
    """Reduce Cartesian offsets in axis order without allocating an (..., 3) tensor."""
    squared = np.square(first[..., 0] - second[..., 0])
    squared += np.square(first[..., 1] - second[..., 1])
    squared += np.square(first[..., 2] - second[..., 2])
    return squared


def solvent_accessible_areas(
    coordinates: FloatArray, radii: FloatArray, frame: FloatArray, *, probe: float, points: int
) -> FloatArray:
    """Shrake–Rupley areas in Å², using a molecule-attached spherical sampling frame."""
    expanded = radii + probe
    samples = _sphere_points(points) @ frame.T
    distances_squared = _squared_distances(coordinates[:, None], coordinates[None, :])
    contacts = distances_squared < (expanded[:, None] + expanded[None, :]) ** 2
    np.fill_diagonal(contacts, False)
    expanded_squared = expanded**2
    areas = 4 * pi * expanded_squared
    for i, candidate in enumerate(contacts):
        neighbors = coordinates[candidate]
        if not len(neighbors):
            continue
        sample_positions = coordinates[i] + expanded[i] * samples
        sample_distances_squared = _squared_distances(sample_positions[:, None], neighbors[None, :])
        buried = np.any(sample_distances_squared < expanded_squared[candidate], axis=1)
        areas[i] *= 1 - np.count_nonzero(buried) / points
    return areas


class MolecularEvaluator:
    """Compile sequence-specific topology once and score interchangeable conformations."""

    def __init__(
        self,
        sequence: str,
        config: EnergyConfig | None = None,
        *,
        hbond_model: HydrogenBondModel = "dssp",
        mj_taper_angstrom: float = 0.0,
    ) -> None:
        self.sequence = normalize_sequence(sequence)
        if len(self.sequence) > MAX_SCORE_RESIDUES:
            raise ValueError(
                f"The molecular evaluator supports at most {MAX_SCORE_RESIDUES} residues"
            )
        self.config = config or EnergyConfig()
        if hbond_model not in ("dssp", "directional-dssp-v1"):
            raise ValueError("Unknown backbone hydrogen-bond model")
        self._directional_hbonds = hbond_model == "directional-dssp-v1"
        self.data = score_data()
        p = self.data.parameters
        if not isfinite(mj_taper_angstrom) or not 0 <= mj_taper_angstrom < p["mj_cutoff_angstrom"]:
            raise ValueError("The MJ taper must be finite and smaller than the contact cutoff")
        self._mj_taper_angstrom = mj_taper_angstrom
        self.electrostatics = electrostatic_constants(self.data)
        self._weights = {name: getattr(self.config, name) for name in TERMS}
        count = len(self.sequence)
        self._vdw = np.tile(
            [p["bondi_radii_angstrom"][symbol] for symbol in BACKBONE_ELEMENTS], count
        )
        covalent = np.tile(
            [p["covalent_radii_angstrom"][symbol] for symbol in BACKBONE_ELEMENTS], count
        )
        backbone_path = (3 * np.arange(count)[:, None] + np.array([0, 1, 2, 2])).ravel()
        branch_depth = np.tile([0, 0, 0, 1], count)
        first, second = np.triu_indices(count * 4, 1)
        bond_distance = (
            np.abs(backbone_path[first] - backbone_path[second])
            + branch_depth[first]
            + branch_depth[second]
        )
        nonbonded = bond_distance > p["excluded_through_backbone_bonds"]
        self._steric_i, self._steric_j = first[nonbonded], second[nonbonded]
        self._steric_min = self._vdw[self._steric_i] + self._vdw[self._steric_j]
        self._hard_min = covalent[self._steric_i] + covalent[self._steric_j]
        self._area_coefficients = (
            np.tile(
                [p["solvation_joule_per_mole_angstrom2"][symbol] for symbol in BACKBONE_ELEMENTS],
                count,
            )
            / p["joule_per_kcal"]
        )

        self._contact_i, self._contact_j = np.triu_indices(
            count, p["mj_minimum_sequence_separation"]
        )
        letter_codes = np.array([self.data.mj_order.index(code) for code in self.sequence])
        self._contact_rt = self.data.mj_rt[
            letter_codes[self._contact_i], letter_codes[self._contact_j]
        ]
        charge_residues = [
            i for i, code in enumerate(self.sequence) if code in p["sidechain_charges"]
        ]
        self._charge_sidechains = np.array(charge_residues, dtype=np.intp)
        group = np.array([0, count - 1, *charge_residues])
        charges = np.array(
            [
                p["terminal_charges"]["n_terminus"],
                p["terminal_charges"]["c_terminus"],
                *(p["sidechain_charges"][self.sequence[i]] for i in charge_residues),
            ]
        )
        ci, cj = np.triu_indices(len(group), 1)
        allowed = np.abs(group[ci] - group[cj]) >= 2
        self._charge_i, self._charge_j = ci[allowed], cj[allowed]
        self._charge_products = charges[self._charge_i] * charges[self._charge_j]
        self._donors, self._acceptors = dssp_candidate_pairs(self.sequence)

    def _centers(self, model: BackboneModel) -> FloatArray:
        coordinates = np.asarray(
            [
                model.coordinates[i, 1] if code == "G" else model.sidechain_centers[i]
                for i, code in enumerate(self.sequence)
            ],
            dtype=np.float64,
        )
        if coordinates.shape != (len(self.sequence), 3) or not np.isfinite(coordinates).all():
            raise ValueError("Invalid side-chain center")
        return coordinates

    def _contacts(self, centers: FloatArray) -> tuple[FloatArray, NDArray[np.bool_]]:
        distance = np.linalg.norm(centers[self._contact_i] - centers[self._contact_j], axis=1)
        return distance, distance <= self.data.parameters["mj_cutoff_angstrom"]

    def contacts(self, model: BackboneModel) -> tuple[Contact, ...]:
        if model.sequence != self.sequence:
            raise ValueError("The contact model sequence differs from the evaluator")
        validate_model_integrity(model)
        distance, accepted = self._contacts(self._centers(model))
        energy = self._contact_rt
        if self._mj_taper_angstrom:
            strength = tapered_contact_strength(
                distance, self.data.parameters["mj_cutoff_angstrom"], self._mj_taper_angstrom
            )
            accepted = strength > 0
            energy = energy * strength
        return tuple(
            Contact(int(i), int(j), float(r), float(energy))
            for i, j, r, energy in zip(
                self._contact_i[accepted],
                self._contact_j[accepted],
                distance[accepted],
                energy[accepted],
                strict=True,
            )
        )

    def _electrostatic(self, model: BackboneModel, centers: FloatArray) -> float:
        coordinates = model.coordinates
        sites = np.vstack((coordinates[0, 0], coordinates[-1, 3], centers[self._charge_sidechains]))
        distance = np.linalg.norm(sites[self._charge_i] - sites[self._charge_j], axis=1)
        if np.any(distance <= 0):
            raise ValueError("Coincident charge centers")
        return float(screened_coulomb(self._charge_products, distance, self.electrostatics).sum())

    def _torsion(self, model: BackboneModel) -> float:
        value = 0.0
        for index, (phi, psi, omega) in enumerate(
            zip(model.torsions.phi, model.torsions.psi, model.torsions.omega, strict=True)
        ):
            category = category_for(self.sequence, index, omega)
            if category is not None and phi is not None and psi is not None:
                probability = rama_probability(category, phi, psi, self.data)
                peak = float(self.data.rama_probabilities[category.value].max())
                value -= log(probability / peak)
        return value

    def _hbond(self, model: BackboneModel) -> float:
        p = self.data.parameters
        pairs = dssp_backbone_geometry(
            model.coordinates,
            self._donors,
            self._acceptors,
            self.data,
            directional=self._directional_hbonds,
        )
        if not len(pairs.donors):
            return 0.0
        scoring = np.zeros((len(self.sequence), len(self.sequence)), dtype=np.float64)
        scoring[pairs.donors, pairs.acceptors] = np.where(
            pairs.energies < p["hbond_cutoff_kcal_per_mole"], pairs.energies, 0.0
        )
        limit = min(p["hbond_acceptors_per_donor"], len(self.sequence))
        return float(np.partition(scoring, limit - 1, axis=1)[:, :limit].sum())

    def steric_torsion_gradient(self, model: BackboneModel) -> tuple[FloatArray, FloatArray]:
        """Return fixed-geometry WCA derivatives per radian, with zero held axes.

        Below the hard overlap cutoff, continue each pair's radial potential
        linearly. An exactly coincident pair has no radial direction. This
        derivative guides proposals and does not relax the score's hard gate.
        """
        if model.sequence != self.sequence or model.geometry_library is not None:
            raise ValueError("Steric torsion gradients require the matching fixed-geometry chain")
        xyz = model.coordinates.reshape(-1, 3)
        separation = xyz[self._steric_i] - xyz[self._steric_j]
        distance = np.linalg.norm(separation, axis=1)
        active = (distance < self._steric_min) & (distance > 0)
        radial_distance = np.maximum(distance[active], self._hard_min[active])
        ratio = (self._steric_min[active] / radial_distance) ** 6
        slope = 12 * ratio * (1 - ratio) / radial_distance
        pair_gradient = (slope / distance[active])[:, None] * separation[active]
        cartesian = np.zeros_like(xyz)
        np.add.at(cartesian, self._steric_i[active], pair_gradient)
        np.add.at(cartesian, self._steric_j[active], -pair_gradient)

        # The changing C/O or O atom and the subsequent residues form a
        # rigidly rotating suffix for each defined phi or psi.
        force = np.cumsum(cartesian[::-1], axis=0)[::-1]
        torque = np.cumsum(np.cross(xyz, cartesian)[::-1], axis=0)[::-1]
        xyz_by_residue = model.coordinates
        n, ca, c = (xyz_by_residue[:, index] for index in range(3))
        phi_axis, psi_axis = ca - n, c - ca
        phi_torque = torque[2::4] - np.cross(ca, force[2::4])
        psi_torque = torque[3::4] - np.cross(c, force[3::4])
        phi = np.einsum("ij,ij->i", phi_axis, phi_torque) / np.linalg.norm(phi_axis, axis=1)
        psi = np.einsum("ij,ij->i", psi_axis, psi_torque) / np.linalg.norm(psi_axis, axis=1)
        phi[[index for index, code in enumerate(self.sequence) if not index or code == "P"]] = 0
        psi[-1] = 0
        return phi, psi

    def evaluate(self, model: BackboneModel) -> ScoreEvaluation:
        if model.sequence != self.sequence:
            return ScoreEvaluation(None, "sequence_mismatch")
        try:
            validate_model_integrity(model)
            if not _geometry_is_valid(model):
                return ScoreEvaluation(None, "invalid_backbone_geometry")
            coordinates = model.coordinates.reshape(-1, 3)
            distance = np.linalg.norm(
                coordinates[self._steric_i] - coordinates[self._steric_j], axis=1
            )
            if np.any(distance < self._hard_min):
                return ScoreEvaluation(None, "severe_backbone_overlap")
            centers = self._centers(model)
            contact_distance, contact = self._contacts(centers)
            if np.any(contact_distance <= 0):
                return ScoreEvaluation(None, "coincident_sidechain_centers")
            p = self.data.parameters
            frame = _frame(*model.coordinates[0, :3])
            exposed = solvent_accessible_areas(
                coordinates,
                self._vdw,
                frame,
                probe=p["sasa_probe_angstrom"],
                points=p["sasa_sphere_points"],
            )
            if self._mj_taper_angstrom:
                strength = tapered_contact_strength(
                    contact_distance, p["mj_cutoff_angstrom"], self._mj_taper_angstrom
                )
                mj = float(np.dot(self._contact_rt, strength))
            else:
                mj = float(self._contact_rt[contact].sum())
            raw = {
                "steric": float(wca_repulsion(distance, self._steric_min).sum()),
                "mj": mj,
                "electrostatic": self._electrostatic(model, centers),
                "torsion": self._torsion(model),
                "hbond": self._hbond(model),
                "solvation": float(np.dot(exposed, self._area_coefficients)),
            }
            rt = self.electrostatics.rt_kcal_per_mole
            weighted = {
                name: self._weights[name] * (value / rt if name in KCAL_TERMS else value)
                for name, value in raw.items()
            }
            objective = Objective(
                total=fsum(weighted.values()),
                units=SCORE_UNITS,
                raw_components=raw,
                weighted_components=weighted,
                raw_units=RAW_UNITS,
            )
        except (ValueError, OverflowError, FloatingPointError):
            return ScoreEvaluation(None, "invalid_molecular_energy")
        return ScoreEvaluation(objective)
