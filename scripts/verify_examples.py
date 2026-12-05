"""Verify the pinned Phase 4 example constructs, optionally against primary data."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "migrations" / "data" / "examples-0004.json"
RCSB = "https://data.rcsb.org/rest/v1/core/"
PDB = "https://www.rcsb.org/"
UNIPROT = "https://rest.uniprot.org/uniprotkb/"
RETRIEVED = "2026-12-05"
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
CONSTRUCTS = {
    "1UAO": "Chignolin",
    "1L2Y": "Trp-cage TC5b",
    "1VII": "Villin headpiece",
}


def sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def fetch(url: str) -> bytes:
    with urlopen(url, timeout=20) as response:
        return response.read()


def source_urls() -> dict[str, str]:
    urls = {
        "P02640.fasta": UNIPROT + "P02640.fasta",
        "P02640.json": UNIPROT + "P02640.json",
    }
    for pdb_id in CONSTRUCTS:
        urls.update(
            {
                f"{pdb_id}.entry.json": RCSB + f"entry/{pdb_id}",
                f"{pdb_id}.entity.json": RCSB + f"polymer_entity/{pdb_id}/1",
                f"{pdb_id}.instance.json": RCSB + f"polymer_entity_instance/{pdb_id}/A",
                f"{pdb_id}.fasta": PDB + f"fasta/entry/{pdb_id}/display",
            }
        )
    return urls


def fasta(data: str, header_prefix: str) -> str:
    lines = data.splitlines()
    if not lines or not lines[0].startswith(header_prefix):
        raise ValueError(f"FASTA does not identify the expected construct {header_prefix}")
    sequence = "".join(line.strip() for line in lines[1:])
    if not sequence or set(sequence) - STANDARD_RESIDUES:
        raise ValueError(f"FASTA contains nonstandard residues for {header_prefix}")
    return sequence


def derive(raw: dict[str, bytes], urls: dict[str, str]) -> dict:
    sources = {
        name: {"url": url, "bytes": len(raw[name]), "sha256": sha(raw[name])}
        for name, url in urls.items()
    }
    examples = []
    for pdb_id, title in CONSTRUCTS.items():
        entry = json.loads(raw[f"{pdb_id}.entry.json"])
        entity = json.loads(raw[f"{pdb_id}.entity.json"])
        instance = json.loads(raw[f"{pdb_id}.instance.json"])
        entity_ids = entity["rcsb_polymer_entity_container_identifiers"]
        chain = instance["rcsb_polymer_entity_instance_container_identifiers"]
        content = entity["entity_poly"]
        fasta_text = raw[f"{pdb_id}.fasta"].decode("utf-8")
        sequence = fasta(fasta_text, f">{pdb_id}_1|Chain A|")
        author_ids = chain["auth_to_entity_poly_seq_mapping"]
        info = entry["rcsb_entry_info"]
        if (
            entry["rcsb_id"] != pdb_id
            or entity_ids["entry_id"] != pdb_id
            or chain["entry_id"] != pdb_id
            or (entity_ids["entity_id"], chain["entity_id"]) != ("1", "1")
            or (chain["asym_id"], chain["auth_asym_id"]) != ("A", "A")
            or entity_ids["asym_ids"] != ["A"]
            or entity_ids["auth_asym_ids"] != ["A"]
            or info["polymer_entity_count"] != 1
            or info["deposited_polymer_entity_instance_count"] != 1
            or info["deposited_modeled_polymer_monomer_count"] != len(sequence)
            or len(author_ids) != len(sequence)
            or not all(item.isdigit() for item in author_ids)
            or content["type"] != "polypeptide(L)"
            or content["nstd_monomer"] != "no"
            or content["rcsb_sample_sequence_length"] != len(sequence)
            or "".join(content["pdbx_seq_one_letter_code"].split()) != sequence
            or "".join(content["pdbx_seq_one_letter_code_can"].split()) != sequence
        ):
            raise ValueError(f"Chain, entity and FASTA did not agree for {pdb_id}")
        if list(range(int(author_ids[0]), int(author_ids[-1]) + 1)) != [int(i) for i in author_ids]:
            raise ValueError(f"The author residue mapping is not contiguous for {pdb_id}")
        accession = entry["rcsb_accession_info"]
        source_url = PDB + "structure/" + pdb_id
        version = f"{accession['major_revision']}.{accession['minor_revision']}"
        provenance = {
            "source": "wwpdb",
            "pdb_id": pdb_id,
            "entity_id": chain["entity_id"],
            "author_chain_id": chain["auth_asym_id"],
            "label_chain_id": chain["asym_id"],
            "author_residue_start": int(author_ids[0]),
            "author_residue_end": int(author_ids[-1]),
            "source_url": source_url,
            "entry_version": version,
            "revision_date": accession["revision_date"][:10],
            "sequence_sha256": sha(sequence.encode("ascii")),
        }
        if pdb_id == "1VII":
            uniprot = json.loads(raw["P02640.json"])
            reference = fasta(raw["P02640.fasta"].decode(), ">sp|P02640|")
            start = reference.find(sequence[1:])
            if (
                "P02640" not in entity_ids["uniprot_ids"]
                or uniprot["primaryAccession"] != "P02640"
                or uniprot["sequence"]["value"] != reference
                or sequence[0] != "M"
                or sequence in reference
                or start < 0
                or reference.count(sequence[1:]) != 1
            ):
                raise ValueError("UniProt did not corroborate the exact 1VII construct boundaries")
            provenance["uniprot_alignment"] = {
                "accession": "P02640",
                "entry_version": uniprot["entryAudit"]["entryVersion"],
                "sequence_version": uniprot["entryAudit"]["sequenceVersion"],
                "construct_begin": 2,
                "construct_end": len(sequence),
                "reference_begin": start + 1,
                "reference_end": start + len(sequence) - 1,
            }
        examples.append(
            {
                "id": str(
                    uuid5(NAMESPACE_URL, f"{source_url}#entity=1&label-chain=A&revision={version}")
                ),
                "title": title,
                "sequence": sequence,
                "provenance": provenance,
            }
        )
        # Sequence-only PDB files are retained locally for offline source checks.
        sources[f"{pdb_id}.fasta"]["fasta"] = fasta_text
    return {
        "retrieved": RETRIEVED,
        "archive_license": "CC0-1.0",
        "license_url": "https://www.wwpdb.org/about/usage-policies",
        "sources": sources,
        "examples": examples,
    }


def verify(snapshot: dict) -> None:
    examples = snapshot["examples"]
    if {item["provenance"]["pdb_id"] for item in examples} != CONSTRUCTS.keys():
        raise ValueError("Unexpected example catalogue")
    for item in examples:
        provenance = item["provenance"]
        pdb_id = provenance["pdb_id"]
        source = snapshot["sources"][f"{pdb_id}.fasta"]
        fasta_bytes = source["fasta"].encode("utf-8")
        observed = fasta(source["fasta"], f">{pdb_id}_1|Chain A|")
        if (
            item["title"] != CONSTRUCTS[pdb_id]
            or len(fasta_bytes) != source["bytes"]
            or sha(fasta_bytes) != source["sha256"]
            or observed != item["sequence"]
            or sha(observed.encode("ascii")) != provenance["sequence_sha256"]
            or provenance["author_residue_end"] - provenance["author_residue_start"] + 1
            != len(observed)
        ):
            raise ValueError(f"Example source check failed for {pdb_id}")
        print(
            f"{item['title']}: {pdb_id} v{provenance['entry_version']}, "
            f"chain A, {len(observed)} residues, SHA-256 {provenance['sequence_sha256']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="cross-check the official sources")
    parser.add_argument(
        "--cache-directory", type=Path, help="retain raw metadata in a local directory"
    )
    args = parser.parse_args()
    if args.cache_directory is not None and not args.download:
        parser.error("--cache-directory requires --download")
    if args.download:
        urls = source_urls()
        with ThreadPoolExecutor(max_workers=8) as pool:
            raw = dict(zip(urls, pool.map(fetch, urls.values()), strict=True))
        current = derive(raw, urls)
        if SNAPSHOT.exists() and json.loads(SNAPSHOT.read_text()) != current:
            raise SystemExit("Upstream example sources changed. The pinned snapshot was preserved.")
        if args.cache_directory is not None:
            args.cache_directory.mkdir(parents=True, exist_ok=True)
            for name, data in raw.items():
                (args.cache_directory / name).write_bytes(data)
        if not SNAPSHOT.exists():
            SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
            SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    verify(json.loads(SNAPSHOT.read_text()))


if __name__ == "__main__":
    main()
