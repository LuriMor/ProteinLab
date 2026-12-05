"""Acquire and verify the pinned Phase 3 scientific reference assets."""

import argparse
import ast
import hashlib
import io
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

DATA = Path(__file__).resolve().parents[1] / "src/proteinlab/engine/data"
CCD = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "HOH",
]
CCD_URL = "https://files.rcsb.org/ligands/download/"
HYDRO_PATH = "https://web.expasy.org/protscale/pscale/Hphob.Doolittle.html"
RAMA_REF = "7b0c33dd2885380f44c49ede639d84d5e87abad9"
RAMA_ROOT = f"https://raw.githubusercontent.com/rlabduke/reference_data/{RAMA_REF}/"
RAMA_PATH = "Top8000/Top8000_ramachandran_pct_contour_grids/"
RAMA_NAMES = ("cispro", "general-noGPIVpreP", "gly-sym", "ileval-nopreP", "prepro-noGP", "transpro")
PB_REF = "ed5b509dd78ab21fa163ecde6bfbacf10ac3eab0"
PB_ROOT = f"https://raw.githubusercontent.com/mtien/PeptideBuilder/{PB_REF}/"
PB_PATH = "PeptideBuilder/Geometry.py"
PB_FIELDS = {
    "CA_N_length": "n_ca",
    "CA_C_length": "ca_c",
    "N_CA_C_angle": "n_ca_c_deg",
    "C_O_length": "c_o",
    "CA_C_O_angle": "ca_c_o_deg",
    "N_CA_C_O_diangle": "terminal_oxygen_deg",
    "peptide_bond": "peptide_c_n",
    "CA_C_N_angle": "ca_c_n_deg",
    "C_N_CA_angle": "c_n_ca_deg",
    "phi": "initial_phi_deg",
    "psi_im1": "initial_psi_deg",
    "omega": "initial_omega_deg",
}
HYDROGEN_WEIGHT = 1.008  # CIAAW abridged standard atomic weight (Da).
NOTICE = """ProteinLab Phase 3 bundled scientific references

wwPDB Chemical Component Dictionary (CCD)
Source: https://www.wwpdb.org/data/ccd and the RCSB individual CIF download service.
The wwPDB archive data are dedicated under CC0 1.0:
https://www.wwpdb.org/about/usage-policies
The CIF archive preserves the original component files. ProteinLab extracts a
typed reference table, neutral/repeat formula and mass arithmetic, and ideal
side-chain template centers. These templates are separate from backbone geometry.

Kyte–Doolittle hydropathy
Source: Kyte and Doolittle, J Mol Biol 157:105–132 (1982), Table 2,
https://doi.org/10.1016/0022-2836(82)90515-0. Numerical values cross-checked
against SIB ProtScale: https://web.expasy.org/protscale/pscale/Hphob.Doolittle.html

PeptideBuilder v1.1.0
Copyright 2018 Tien, Sydykova, Meyer, Wilke. MIT license, bundled alongside.
Source: https://github.com/mtien/PeptideBuilder/tree/ed5b509dd78ab21fa163ecde6bfbacf10ac3eab0
Citation: Tien et al., PeerJ 1:e80 (2013), https://doi.org/10.7717/peerj.80.
ProteinLab extracts the numerical backbone fields into a new table and uses an
independent implementation of NeRF (Parsons et al., https://doi.org/10.1002/jcc.20237).

Richardson Lab at Duke University, Top8000 Ramachandran contour grids
Copyright (c) 2016–2026 David C. Richardson, Jane S. Richardson, and contributors.
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
Source: https://github.com/rlabduke/reference_data/tree/7b0c33dd2885380f44c49ede639d84d5e87abad9
Citation: Williams et al., MolProbity: More and better reference data for improved
all-atom structure validation, Protein Science 27:293–315 (2018),
https://doi.org/10.1002/pro.3330.
The ZIP contains unmodified source grids. ProteinLab reconstructs sparse grids
with zero-valued omitted cells, interpolates periodic contour ranks, and offers
uniform sampling of favored grid centers. The archived grids are unchanged.
"""


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def parsed_cif(source: bytes) -> dict:
    return MMCIF2Dict(io.StringIO(source.decode("utf-8")))


def formula_text(counts: Counter[str]) -> str:
    return "".join(
        symbol + (str(counts[symbol]) if counts[symbol] > 1 else "")
        for symbol in sorted(counts)
        if counts[symbol] > 0
    )


def chemistry(components: dict[str, bytes], scale: bytes) -> dict:
    table = {
        identity.upper(): float(value)
        for identity, value in re.findall(
            r"\b([A-Z][a-z]{2}):\s*([-+]?\d+\.\d+)", scale.decode("utf-8")
        )
    }
    if set(table) != set(CCD) - {"HOH"}:
        raise ValueError("The named hydropathy table does not cover exactly 20 standard residues")
    water = parsed_cif(components["HOH"])
    water_mass = float(water["_chem_comp.formula_weight"][0])
    output = {}
    for name in CCD[:-1]:
        cif = parsed_cif(components[name])
        component = {
            name[11:]: values[0] for name, values in cif.items() if name.startswith("_chem_comp.")
        }
        atom = {
            name[16:]: values for name, values in cif.items() if name.startswith("_chem_comp_atom.")
        }
        bond = {
            name[16:]: values for name, values in cif.items() if name.startswith("_chem_comp_bond.")
        }
        charge = int(component["pdbx_formal_charge"])
        if charge != (1 if name in {"ARG", "HIS", "LYS"} else 0):
            raise ValueError(f"Unexpected charge state in CCD component {name}")
        atoms = [
            {
                "name": label,
                "element": element,
                "formal_charge": int(atom_charge),
                "aromatic": aromatic == "Y",
                "leaving": leaving == "Y",
                "stereo": stereo,
                "xyz_angstrom": [float(x), float(y), float(z)],
            }
            for label, element, atom_charge, aromatic, leaving, stereo, x, y, z in zip(
                atom["atom_id"],
                atom["type_symbol"],
                atom["charge"],
                atom["pdbx_aromatic_flag"],
                atom["pdbx_leaving_atom_flag"],
                atom["pdbx_stereo_config"],
                *(atom[f"pdbx_model_Cartn_{axis}_ideal"] for axis in "xyz"),
                strict=True,
            )
        ]
        elements = Counter(item["element"] for item in atoms)
        declared = Counter(
            {
                element: int(count or 1)
                for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", component["formula"])
            }
        )
        if elements != declared or sum(item["formal_charge"] for item in atoms) != charge:
            raise ValueError(f"Atom inventory disagrees with component {name}")
        neutral = declared.copy()
        neutral["H"] -= charge
        repeat = neutral.copy()
        repeat.subtract({"H": 2, "O": 1})
        code = component["one_letter_code"]
        mass = float(component["formula_weight"]) - HYDROGEN_WEIGHT * charge
        output[code] = {
            "code": code,
            "component_id": name,
            "name": component["name"].title(),
            "component_type": component["type"],
            "component_formula": formula_text(declared),
            "component_charge": charge,
            "component_mass_da": float(component["formula_weight"]),
            "neutral_free_formula": formula_text(neutral),
            "neutral_free_mass_da": round(mass, 3),
            "repeat_formula": formula_text(repeat),
            "repeat_mass_da": round(mass - water_mass, 3),
            "hydropathy": table[name],
            "modified_date": component["pdbx_modified_date"],
            "ideal_coordinate_source": component["pdbx_ideal_coordinates_details"],
            "atoms": atoms,
            "bonds": [
                {"atom_1": a, "atom_2": b, "order": order, "aromatic": aromatic == "Y"}
                for a, b, order, aromatic in zip(
                    bond["atom_id_1"],
                    bond["atom_id_2"],
                    bond["value_order"],
                    bond["pdbx_aromatic_flag"],
                    strict=True,
                )
            ],
        }
    if set(output) != set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("CCD identities are not bijective")
    return output


def backbone_parameters(source: bytes) -> dict:
    output = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.ClassDef):
            continue
        for method in node.body:
            if not isinstance(method, ast.FunctionDef) or method.name != "__init__":
                continue
            values = {}
            for statement in method.body:
                if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                    continue
                name = statement.targets[0]
                if isinstance(name, ast.Attribute) and (
                    name.attr in PB_FIELDS or name.attr == "residue_name"
                ):
                    values[name.attr] = ast.literal_eval(statement.value)
            if values:
                output[values["residue_name"]] = {
                    target: values[key] for key, target in PB_FIELDS.items()
                }
    if set(output) != set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("PeptideBuilder data do not cover exactly 20 residues")
    return output


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def archive_bytes(sources: dict[str, bytes]) -> bytes:
    stream = io.BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(sources.items()):
            member = ZipInfo(name)
            archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def bundled_assets() -> tuple[dict[str, bytes], dict]:
    files = {
        **{f"{name}.cif": CCD_URL + f"{name}.cif" for name in CCD},
        **{
            f"rama8000-{name}.data": RAMA_ROOT + RAMA_PATH + f"rama8000-{name}.data"
            for name in RAMA_NAMES
        },
        "ramachandran-license.txt": RAMA_ROOT + "LICENSE",
        "ramachandran-source.txt": RAMA_ROOT + RAMA_PATH + "README",
        "peptidebuilder-license.txt": PB_ROOT + "LICENSE",
        "Geometry.py": PB_ROOT + PB_PATH,
        "hydropathy.html": HYDRO_PATH,
    }
    with ThreadPoolExecutor(max_workers=8) as pool:
        raw = dict(zip(files, pool.map(fetch, files.values()), strict=True))
    ccd = {name: raw[f"{name}.cif"] for name in CCD}
    rama = {name: value for name, value in raw.items() if name.endswith(".data")}
    assets = {
        "ccd-source.zip": archive_bytes({f"{name}.cif": data for name, data in ccd.items()}),
        "chemistry.json": json_bytes(chemistry(ccd, raw["hydropathy.html"])),
        "backbone-parameters.json": json_bytes(backbone_parameters(raw["Geometry.py"])),
        "ramachandran.zip": archive_bytes(rama),
        **{
            name: value.rstrip(b"\r\n") + b"\n"
            for name, value in raw.items()
            if name.endswith(".txt")
        },
        "source-notice.txt": NOTICE.encode(),
    }
    source_manifest = {
        "versions": {
            "chemistry": "ccd20-2026-12-05-" + checksum(assets["chemistry.json"])[:12],
            "geometry": "nerf-backbone-v1-pb1.1.0-" + PB_REF[:12],
            "ramachandran": "top8000-" + RAMA_REF[:12],
        },
        "sources": {
            name: {"url": url, "sha256": checksum(raw[name]), "bytes": len(raw[name])}
            for name, url in files.items()
        },
        "assets": {
            name: {"sha256": checksum(value), "bytes": len(value)} for name, value in assets.items()
        },
    }
    return assets, source_manifest


def verify() -> None:
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    for name, record in manifest["assets"].items():
        data = (DATA / name).read_bytes()
        if checksum(data) != record["sha256"] or len(data) != record["bytes"]:
            raise SystemExit(f"Phase 3 asset hash/size mismatch: {name}")
    for archive_name in ("ccd-source.zip", "ramachandran.zip"):
        with ZipFile(DATA / archive_name) as archive:
            for name in archive.namelist():
                data = archive.read(name)
                source = manifest["sources"][name]
                if checksum(data) != source["sha256"] or len(data) != source["bytes"]:
                    raise SystemExit(f"Phase 3 source hash/size mismatch: {name}")
    print(f"Verified {len(manifest['assets'])} bundled assets and all archived source checksums")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="rebuild pinned assets from primary sources"
    )
    options = parser.parse_args()
    if options.download:
        assets, manifest = bundled_assets()
        current = DATA / "manifest.json"
        if current.exists() and manifest["sources"] != json.loads(current.read_bytes())["sources"]:
            raise SystemExit(
                "The upstream source bytes changed. The bundled snapshot was preserved."
            )
        DATA.mkdir(parents=True, exist_ok=True)
        for name, value in assets.items():
            (DATA / name).write_bytes(value)
        current.write_bytes(json_bytes(manifest))
    verify()


if __name__ == "__main__":
    main()
