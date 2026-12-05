"""Versioned CCD reference chemistry for the 20 standard peptide residues."""

import json
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from importlib.resources import files

from proteinlab.engine.contracts import RESIDUES

DATA = files("proteinlab.engine").joinpath("data")
HYDROPATHY_SCALE = "Kyte–Doolittle (1982)"
PROTONATION_POLICY = (
    "Reference atoms and charges describe the CCD component state. "
    "Neutral free and incorporated repeat values are stoichiometric references in daltons. "
    "The polymer backbone has no assigned pH, terminal protonation or partial charges."
)
UNAVAILABLE_PROPERTIES = (
    "Polymer pH-dependent protonation and partial charges",
    "State-specific hydrogen-bond donor and acceptor assignment",
    "Force-field radii and side-chain rotamer parameters",
)

Vector3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class AtomTemplate:
    name: str
    element: str
    formal_charge: int
    aromatic: bool
    leaving: bool
    stereo: str
    xyz_angstrom: Vector3


@dataclass(frozen=True, slots=True)
class BondTemplate:
    atom_1: str
    atom_2: str
    order: str
    aromatic: bool


@dataclass(frozen=True, slots=True)
class ResidueChemistry:
    code: str
    component_id: str
    name: str
    component_type: str
    component_formula: str
    component_charge: int
    component_mass_da: float
    neutral_free_formula: str
    neutral_free_mass_da: float
    repeat_formula: str
    repeat_mass_da: float
    hydropathy: float
    modified_date: str
    ideal_coordinate_source: str
    atoms: tuple[AtomTemplate, ...]
    bonds: tuple[BondTemplate, ...]

    @property
    def aromatic(self) -> bool:
        return any(atom.aromatic for atom in self.atoms)

    @property
    def sidechain_heavy_atoms(self) -> tuple[AtomTemplate, ...]:
        backbone = {"N", "CA", "C", "O", "OXT"}
        return tuple(
            atom for atom in self.atoms if atom.element != "H" and atom.name not in backbone
        )


@cache
def _manifest() -> dict:
    return json.loads(DATA.joinpath("manifest.json").read_bytes())


def dataset_version(kind: str) -> str:
    return _manifest()["versions"][kind]


def asset(name: str) -> bytes:
    """Read a bundled reference's exact bytes and verify its stored identity."""
    record = _manifest()["assets"][name]
    content = DATA.joinpath(name).read_bytes()
    if len(content) != record["bytes"] or sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"Bundled scientific asset failed verification: {name}")
    return content


@cache
def _registry() -> dict[str, ResidueChemistry]:
    records = json.loads(asset("chemistry.json"))
    if records.keys() != RESIDUES:
        raise ValueError("Chemistry registry must contain exactly the 20 standard residues")
    result = {}
    for code, item in records.items():
        atoms = tuple(
            AtomTemplate(**{**atom, "xyz_angstrom": tuple(atom["xyz_angstrom"])})
            for atom in item.pop("atoms")
        )
        bonds = tuple(BondTemplate(**bond) for bond in item.pop("bonds"))
        labels = {atom.name for atom in atoms}
        if len(labels) != len(atoms) or not {"N", "CA", "C", "O", "OXT"} <= labels:
            raise ValueError(f"Invalid atom graph for residue {code}")
        if any(bond.atom_1 not in labels or bond.atom_2 not in labels for bond in bonds):
            raise ValueError(f"Unknown bond endpoint in residue {code}")
        result[code] = ResidueChemistry(**item, atoms=atoms, bonds=bonds)
    return result


def residue(code: str) -> ResidueChemistry:
    """Return an immutable sourced component for a standard one-letter code."""
    if not code.isascii() or code.upper() not in RESIDUES:
        raise ValueError("Use a standard one-letter amino-acid code")
    return _registry()[code.upper()]


def residues() -> tuple[ResidueChemistry, ...]:
    return tuple(_registry().values())
