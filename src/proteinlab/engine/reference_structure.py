"""Validate monomer structures from known prediction formats without I/O."""

import json
import re
from dataclasses import dataclass
from io import StringIO
from math import isfinite

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from proteinlab.engine.chemistry import ResidueChemistry, residue
from proteinlab.engine.contracts import RESIDUES
from proteinlab.engine.geometry import BACKBONE_ATOMS

# The public ESMFold v1 endpoint accepts sequences up to 400 residues.
MAX_REFERENCE_RESIDUES = 400
Coordinates = tuple[float, float, float]
AFDB_JSON_CONFIDENCE = "afdb-residue-plddt-json"
AFDB_CIF_CONFIDENCE = "afdb-modelcif-residue-plddt"
ESMFOLD_CA_CONFIDENCE = "esmfold-v1-pdb-ca-plddt-scaled-from-0-1"
_POSITIVE_INT = re.compile(r"[1-9][0-9]*")


@dataclass(frozen=True, slots=True)
class ReferenceAtom:
    residue_index: int
    residue_name: str
    atom_name: str
    element: str
    xyz_angstrom: Coordinates


@dataclass(frozen=True, slots=True)
class ReferenceResidue:
    residue_index: int
    residue_name: str
    auth_seq_id: int
    insertion_code: str


@dataclass(frozen=True, slots=True)
class ReferenceStructure:
    chain_id: str
    sequence: str
    residues: tuple[ReferenceResidue, ...]
    atoms: tuple[ReferenceAtom, ...]
    ca_plddt: tuple[float, ...] | None
    pae_angstrom: tuple[tuple[float, ...], ...] | None
    confidence_source: str | None

    @property
    def ca_coordinates(self) -> tuple[Coordinates, ...]:
        ca_by_index = {
            atom.residue_index: atom.xyz_angstrom for atom in self.atoms if atom.atom_name == "CA"
        }
        return tuple(ca_by_index[residue.residue_index] for residue in self.residues)


def validate_reference_sequence(sequence: str) -> None:
    if not 1 <= len(sequence) <= MAX_REFERENCE_RESIDUES or any(
        code not in RESIDUES for code in sequence
    ):
        raise ValueError(
            f"Reference predictions require 1–{MAX_REFERENCE_RESIDUES} standard amino acid residues"
        )


def _bounded_number(value: object, limit: float) -> float:
    if type(value) not in (int, float, str):
        raise ValueError("Invalid confidence value")
    number = float(value)
    if not isfinite(number) or not 0 <= number <= limit:
        raise ValueError("Confidence is outside the producer's supported range")
    return number


def _check_atom(
    atom: ReferenceAtom,
    components: tuple[ResidueChemistry, ...],
    seen: set[tuple[int, str]],
) -> None:
    index = atom.residue_index
    identity = (index, atom.atom_name)
    if (
        not 1 <= index <= len(components)
        or atom.residue_name != components[index - 1].component_id
        or identity in seen
        or (atom.atom_name == "OXT" and index != len(components))
        or not any(
            atom.atom_name == site.name and atom.element == site.element
            for site in components[index - 1].atoms
        )
        or not all(isfinite(value) for value in atom.xyz_angstrom)
    ):
        raise ValueError("Invalid, duplicate or mis-mapped reference atom")
    seen.add(identity)


def _check_backbone_coverage(seen: set[tuple[int, str]], length: int) -> None:
    if any((index, atom) not in seen for index in range(1, length + 1) for atom in BACKBONE_ATOMS):
        raise ValueError("Reference does not contain a complete backbone for every query residue")


def parse_esmfold_structure(content: bytes, sequence: str) -> ReferenceStructure:
    """Read the Atlas v1 live PDB with its provider-specific 0–1 atom pLDDT."""
    validate_reference_sequence(sequence)
    lines = content.decode("ascii").splitlines()
    if "TITLE     ESMFOLD V1 PREDICTION FOR INPUT" not in [line.rstrip() for line in lines]:
        raise ValueError("Unexpected ESMFold producer title")
    components = tuple(residue(code) for code in sequence)
    names = tuple(component.component_id for component in components)
    atoms = []
    confidence = {}
    seen: set[tuple[int, str]] = set()
    for line in lines:
        if line.startswith(("HETATM", "MODEL ", "ENDMDL")):
            raise ValueError("Expected a single ESMFold protein model")
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 78 or (line[16], line[21], line[26]) != (" ", "A", " "):
            raise ValueError("Invalid ESMFold atom row")
        index = int(line[22:26])
        name = line[12:16].strip()
        atom = ReferenceAtom(
            index,
            line[17:20],
            name,
            line[76:78].strip(),
            (float(line[30:38]), float(line[38:46]), float(line[46:54])),
        )
        _check_atom(atom, components, seen)
        plddt = _bounded_number(line[60:66], 1)
        if name == "CA":
            confidence[index] = 100 * plddt
        atoms.append(atom)
    _check_backbone_coverage(seen, len(names))
    residues = tuple(ReferenceResidue(i, name, i, "") for i, name in enumerate(names, 1))
    return ReferenceStructure(
        "A",
        sequence,
        residues,
        tuple(atoms),
        tuple(confidence[i] for i in range(1, len(names) + 1)),
        None,
        ESMFOLD_CA_CONFIDENCE,
    )


def _atom_rows(document: MMCIF2Dict):
    fields = (
        "group_PDB",
        "pdbx_PDB_model_num",
        "label_asym_id",
        "auth_asym_id",
        "label_entity_id",
        "label_seq_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "label_alt_id",
        "label_comp_id",
        "auth_comp_id",
        "label_atom_id",
        "auth_atom_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    )
    return zip(*(document[f"_atom_site.{name}"] for name in fields), strict=True)


def _read_afdb_atoms(
    document: MMCIF2Dict, sequence: str, expected_chain: str
) -> tuple[tuple[ReferenceResidue, ...], tuple[ReferenceAtom, ...]]:
    components = tuple(residue(code) for code in sequence)
    names = tuple(component.component_id for component in components)
    indices = tuple(str(i) for i in range(1, len(names) + 1))
    (entity,) = document["_entity_poly.entity_id"]
    if (
        document["_entity_poly.type"] != ["polypeptide(L)"]
        or document["_entity_poly.pdbx_strand_id"] != [expected_chain]
        or tuple(document["_entity_poly_seq.num"]) != indices
        or tuple(document["_entity_poly_seq.mon_id"]) != names
        or document["_entity_poly_seq.entity_id"] != [entity] * len(names)
    ):
        raise ValueError("AFDB protein chain does not match the requested sequence")
    seen: set[tuple[int, str]] = set()
    residues = {}
    atoms = []
    label_chains = set()
    for row in _atom_rows(document):
        (
            kind,
            model,
            label_chain,
            auth_chain,
            atom_entity,
            label_index,
            auth_index,
            insertion,
            alt,
            residue_name,
            auth_name,
            atom_name,
            auth_atom,
            element,
            x,
            y,
            z,
        ) = row
        if (
            kind != "ATOM"
            or model != "1"
            or auth_chain != expected_chain
            or atom_entity != entity
            or alt not in (".", "?")
            or residue_name != auth_name
            or atom_name != auth_atom
            or not _POSITIVE_INT.fullmatch(label_index)
        ):
            raise ValueError("Invalid AFDB atom-site identity")
        index = int(label_index)
        if insertion not in (".", "?") and not re.fullmatch(r"[A-Za-z0-9]", insertion):
            raise ValueError("Invalid AFDB insertion code")
        mapped = ReferenceResidue(
            index, residue_name, int(auth_index), "" if insertion in (".", "?") else insertion
        )
        if residues.setdefault(index, mapped) != mapped:
            raise ValueError("Ambiguous AFDB residue numbering")
        atom = ReferenceAtom(
            index, residue_name, atom_name, element, (float(x), float(y), float(z))
        )
        _check_atom(atom, components, seen)
        label_chains.add(label_chain)
        atoms.append(atom)
    _check_backbone_coverage(seen, len(names))
    author_ids = {(residue.auth_seq_id, residue.insertion_code) for residue in residues.values()}
    if len(author_ids) != len(names) or label_chains != {expected_chain}:
        raise ValueError("Expected one unambiguous AFDB chain")
    return tuple(residues[i] for i in range(1, len(names) + 1)), tuple(atoms)


def _afdb_modelcif_plddt(
    document: MMCIF2Dict, residues: tuple[ReferenceResidue, ...], chain: str
) -> tuple[float, ...] | None:
    if "_ma_qa_metric.name" not in document:
        return None
    metric_ids = [
        key
        for key, name, mode in zip(
            document["_ma_qa_metric.id"],
            document["_ma_qa_metric.name"],
            document["_ma_qa_metric.mode"],
            strict=True,
        )
        if name.casefold() == "plddt" and mode == "local"
    ]
    if not metric_ids:
        return None
    (metric,) = metric_ids
    fields = (
        "metric_id",
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "model_id",
        "metric_value",
    )
    values = {}
    for key, row_chain, number, name, model, score in zip(
        *(document[f"_ma_qa_metric_local.{field}"] for field in fields), strict=True
    ):
        if key != metric:
            continue
        index = int(number)
        if (
            row_chain != chain
            or model != "1"
            or not 1 <= index <= len(residues)
            or index in values
            or residues[index - 1].residue_name != name
        ):
            raise ValueError("AFDB ModelCIF confidence does not match the structure")
        values[index] = _bounded_number(score, 100)
    if len(values) != len(residues):
        raise ValueError("AFDB ModelCIF confidence must cover the exact query")
    return tuple(values[i] for i in range(1, len(residues) + 1))


def _afdb_json_plddt(content: bytes, length: int) -> tuple[float, ...]:
    document = json.loads(content)
    numbers = document["residueNumber"]
    if numbers != list(range(1, length + 1)) or any(type(value) is not int for value in numbers):
        raise ValueError("AFDB confidence indices must cover the exact query")
    scores = document["confidenceScore"]
    if not isinstance(scores, list) or len(scores) != length:
        raise ValueError("AFDB confidence count must match the query")
    return tuple(_bounded_number(value, 100) for value in scores)


def _afdb_pae(content: bytes, length: int) -> tuple[tuple[float, ...], ...]:
    document = json.loads(content)
    if not isinstance(document, list) or len(document) != 1:
        raise ValueError("Expected one AFDB PAE object")
    (data,) = document
    matrix = data["predicted_aligned_error"]
    bounds = data["max_predicted_aligned_error"]
    if type(bounds) not in (int, float) or not isfinite(bounds) or bounds < 0:
        raise ValueError("Invalid AFDB PAE scale")
    if (
        not isinstance(matrix, list)
        or len(matrix) != length
        or any(not isinstance(row, list) or len(row) != length for row in matrix)
    ):
        raise ValueError("AFDB PAE dimensions must match the exact query")
    return tuple(tuple(_bounded_number(value, bounds) for value in row) for row in matrix)


def parse_afdb_structure(
    content: bytes,
    sequence: str,
    chain_id: str,
    plddt_json: bytes | None = None,
    pae_json: bytes | None = None,
) -> tuple[ReferenceStructure, str | None]:
    """Read the exact AFDB monomer and return its declared AlphaFold software version."""
    validate_reference_sequence(sequence)
    try:
        document = MMCIF2Dict(StringIO(content.decode("utf-8")))
        residues, atoms = _read_afdb_atoms(document, sequence, chain_id)
        local = _afdb_modelcif_plddt(document, residues, chain_id)
        confidence = (
            _afdb_json_plddt(plddt_json, len(sequence)) if plddt_json is not None else local
        )
        if (
            local is not None
            and confidence is not None
            and any(
                abs(model_value - json_value) > 0.011
                for model_value, json_value in zip(local, confidence, strict=True)
            )
        ):
            raise ValueError("AFDB confidence artifacts disagree")
        pae = _afdb_pae(pae_json, len(sequence)) if pae_json is not None else None
        software = dict(
            zip(
                document.get("_software.name", []),
                document.get("_software.version", []),
                strict=True,
            )
        )
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError("Malformed AFDB structure or confidence artifact") from error
    source = (
        AFDB_JSON_CONFIDENCE if plddt_json is not None else AFDB_CIF_CONFIDENCE if local else None
    )
    return ReferenceStructure(
        chain_id, sequence, residues, atoms, confidence, pae, source
    ), software.get("AlphaFold")
