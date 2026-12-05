"""Read the versioned local PDB/mmCIF backbone exports with strict identity mapping."""

from io import StringIO

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.PDBExceptions import PDBConstructionException
from numpy.typing import NDArray

from proteinlab.engine.chemistry import residue
from proteinlab.engine.geometry import BACKBONE_ATOMS, BACKBONE_ELEMENTS, CHAIN_ID

MAX_ANALYSIS_RESIDUES = 256
BACKBONE_LAYOUT = tuple(zip(BACKBONE_ATOMS, BACKBONE_ELEMENTS, strict=True))


def read_pdb_backbone(content: str, sequence: str) -> NDArray[np.float64]:
    sites = read_pdb_sites(content, sequence, (BACKBONE_LAYOUT,) * len(sequence))
    return np.asarray(sites)


def read_pdb_sites(
    content: str,
    sequence: str,
    layout: tuple[tuple[tuple[str, str], ...], ...],
) -> tuple[NDArray[np.float64], ...]:
    """Read exported residues in the supplied canonical atom order, allowing variable counts."""
    if not 1 <= len(sequence) <= MAX_ANALYSIS_RESIDUES:
        raise ValueError("The saved sequence is outside the backbone analysis size limit")
    try:
        protein = PDBParser(PERMISSIVE=False).get_structure("saved", StringIO(content))
    except (PDBConstructionException, IndexError) as error:
        raise ValueError("Invalid saved backbone PDB") from error
    models = list(protein.get_models())
    if len(models) != 1 or models[0].serial_num != 1 or tuple(models[0].child_dict) != (CHAIN_ID,):
        raise ValueError("The saved backbone must contain model 1 and chain A")
    positions = []
    chain = models[0][CHAIN_ID]
    if len(chain) != len(sequence):
        raise ValueError("The saved backbone length does not match the run sequence")
    for number, (site, code, atoms) in enumerate(
        zip(chain, sequence, layout, strict=True), start=1
    ):
        if site.id != (" ", number, " ") or site.resname != residue(code).component_id:
            raise ValueError("The saved backbone residue map does not match the run sequence")
        if set(site.child_dict) != {name for name, _ in atoms}:
            raise ValueError("The saved structure does not match the expected residue atom names")
        coordinates = []
        for name, element in atoms:
            atom = site[name]
            if atom.element != element or atom.is_disordered():
                raise ValueError("The saved backbone atom identity is invalid")
            coordinates.append(atom.coord)
        # Bio.PDB reads PDB coordinates as float32. Restore the exact exported decimal places.
        values = np.round(np.asarray(coordinates, dtype=np.float64), decimals=3)
        if not np.isfinite(values).all():
            raise ValueError("The saved structure coordinates must be finite")
        positions.append(values)
    return tuple(positions)


def read_mmcif_backbone(content: str, sequence: str) -> NDArray[np.float64]:
    """Read atom-site values without downcasting the six-decimal saved coordinates."""
    values = read_mmcif_sites(content, sequence, (BACKBONE_LAYOUT,) * len(sequence))
    return values.reshape(-1, 4, 3)


def read_mmcif_sites(
    content: str,
    sequence: str,
    layout: tuple[tuple[tuple[str, str], ...], ...],
) -> NDArray[np.float64]:
    """Read canonical atom coordinates, preserving the saved mmCIF precision."""
    if not 1 <= len(sequence) <= MAX_ANALYSIS_RESIDUES or len(layout) != len(sequence):
        raise ValueError("The saved sequence is outside the backbone analysis size limit")
    try:
        document = MMCIF2Dict(StringIO(content))
        fields = (
            "group_PDB",
            "label_alt_id",
            "pdbx_PDB_ins_code",
            "pdbx_PDB_model_num",
            "label_asym_id",
            "auth_asym_id",
            "label_seq_id",
            "auth_seq_id",
            "label_comp_id",
            "auth_comp_id",
            "label_atom_id",
            "auth_atom_id",
            "type_symbol",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        )
        rows = list(zip(*(document[f"_atom_site.{name}"] for name in fields), strict=True))
    except (KeyError, IndexError) as error:
        raise ValueError("Invalid saved backbone mmCIF atom site table") from error
    positions = {}
    for *site, x, y, z in rows:
        kind, alt, insertion, model, chain, author_chain, number, author_number, *atom = site
        if (kind, alt, insertion, model, chain, author_chain) != (
            "ATOM",
            ".",
            "?",
            "1",
            CHAIN_ID,
            CHAIN_ID,
        ) or number != author_number:
            raise ValueError("The saved mmCIF model, chain or numbering is invalid")
        key = (number, *atom)
        if key in positions:
            raise ValueError("Duplicate saved mmCIF atom identity")
        positions[key] = (float(x), float(y), float(z))
    expected = [
        (str(number), component, component, name, name, element)
        for number, (code, names) in enumerate(zip(sequence, layout, strict=True), start=1)
        for component in (residue(code).component_id,)
        for name, element in names
    ]
    if set(expected) != positions.keys():
        raise ValueError("The saved mmCIF atom map does not match the run sequence")
    values = np.asarray([positions[key] for key in expected])
    if not np.isfinite(values).all():
        raise ValueError("The saved backbone coordinates must be finite")
    return values
