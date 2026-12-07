"""Prepare exact-query donor metrics from explicitly screened QUARK text banks."""

import re
from bz2 import BZ2File
from collections.abc import Collection
from hashlib import sha256
from io import BytesIO
from math import isfinite

import numpy as np

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.research.fragment_metric import MIN_SUPPORT, estimate_fragment_distances
from proteinlab.research.fragment_metric_packet import (
    PreparedFragmentMetric,
    pack_fragment_metric,
    read_fragment_metric,
)

_DEPTH = 200
_MAX_SEQUENCE = 128
_MAX_COMPRESSED_BYTES = 64 * 1024**2
_MAX_LINE_BYTES = 1024
_ACCESSION = re.compile(r"[A-Z0-9]{4}")
_CHAIN = re.compile(rb"[0-9a-z]{4}[A-Za-z0-9_]?", re.IGNORECASE)


def _fields(stream: BZ2File) -> list[bytes]:
    line = stream.readline(_MAX_LINE_BYTES + 1)
    if not line or len(line) > _MAX_LINE_BYTES:
        raise ValueError("Truncated or overlong QUARK bank line")
    return line.split()


def _read_bank(
    compressed: bytes, width: int, sequence_length: int, exclude: frozenset[str]
) -> tuple[dict, dict, int]:
    window_count = sequence_length - width + 1
    seen = np.zeros((window_count, _DEPTH), dtype=bool)
    placements = {}
    coordinates = {}
    retained = 0
    with BZ2File(BytesIO(compressed)) as stream:
        for _ in range(seen.size):
            chain_bytes, donor_bytes, score_bytes, query_bytes, rank_bytes = _fields(stream)
            donor, query, rank = map(int, (donor_bytes, query_bytes, rank_bytes))
            if (
                _CHAIN.fullmatch(chain_bytes) is None
                or not isfinite(float(score_bytes))
                or donor < 0
                or not 0 <= query < window_count
                or not 0 <= rank < _DEPTH
                or seen[query, rank]
            ):
                raise ValueError("Invalid or repeated QUARK bank window")
            seen[query, rank] = True
            chain = chain_bytes.decode("ascii")
            retain = chain[:4].upper() not in exclude
            if retain:
                retained += 1
                positions = placements.setdefault(chain, {})
                points = coordinates.setdefault(chain, {})
            for offset in range(width):
                values = _fields(stream)
                if len(values) != 17 or values[4] not in (b"C", b"E", b"H"):
                    raise ValueError("Invalid QUARK donor residue row")
                point = tuple(map(float, values[1:4]))
                if not all(map(isfinite, point)):
                    raise ValueError("Nonfinite QUARK donor coordinates")
                if retain:
                    site = query + offset
                    index = donor + offset
                    if points.setdefault(index, point) != point:
                        raise ValueError("Conflicting coordinates for a QUARK donor residue")
                    placement = (rank, abs(2 * offset - width + 1), index)
                    if site not in positions or placement < positions[site]:
                        positions[site] = placement
        if stream.read(1):
            raise ValueError("Trailing data after the complete QUARK bank")
    return placements, coordinates, retained


def prepare_quark_fragment_metric(
    sequence: str,
    compressed_bank: bytes,
    *,
    width: int,
    bank_sha256: str,
    bank_query_sha256: str,
    denied_pdbs: Collection[str],
) -> tuple[PreparedFragmentMetric, dict]:
    """Build and bind the donor metric using a pinned bank and external sequence screen.

    Every allowable query start must contain all 200 distinct original ranks.
    Each admitted donor PDB contributes at most one vote per modeled distance.
    The caller supplies the query digest and whole-PDB denials from the
    sequence-screen receipt. The legacy bank itself carries no query sequence.
    """
    sequence = normalize_sequence(sequence)
    length = len(sequence)
    if length > _MAX_SEQUENCE or type(width) is not int or not 4 <= width <= min(20, length):
        raise ValueError("QUARK metric width must be 4–20 residues within a query up to 128")
    if (
        not isinstance(compressed_bank, bytes)
        or not 0 < len(compressed_bank) <= _MAX_COMPRESSED_BYTES
    ):
        raise ValueError("Expected a nonempty bounded QUARK bank as bytes")
    if sha256(sequence.encode("ascii")).hexdigest() != bank_query_sha256:
        raise ValueError("QUARK bank query digest does not match the exact sequence")
    if sha256(compressed_bank).hexdigest() != bank_sha256:
        raise ValueError("QUARK bank checksum does not match the preparation receipt")
    exclude = frozenset(denied_pdbs)
    if not exclude or any(
        not isinstance(pdb, str) or not _ACCESSION.fullmatch(pdb) for pdb in exclude
    ):
        raise ValueError("A whole-PDB screen with uppercase accession IDs is required")
    try:
        placements, coordinates, retained = _read_bank(compressed_bank, width, length, exclude)
    except (EOFError, OSError, ValueError) as error:
        raise ValueError(f"Invalid screened QUARK bank ({error})") from error
    if not placements:
        raise ValueError("The QUARK bank has no surviving donor placements")
    stats = estimate_fragment_distances(length, placements, coordinates)
    payload = pack_fragment_metric(sequence, *stats)
    result = read_fragment_metric(sequence, payload)
    provenance = {
        "method": "screened-quark-fragment-distance-metric-v1",
        "width": width,
        "bank_sha256": bank_sha256,
        "bank_query_sha256": bank_query_sha256,
        "packet_sha256": result.packet_sha256,
        "whole_pdb_filter_sha256": sha256("\n".join(sorted(exclude)).encode("ascii")).hexdigest(),
        "retained_windows": retained,
        "retained_donor_pdbs": len({chain[:4].upper() for chain in placements}),
        "covered_query_sites": len({idx for matches in placements.values() for idx in matches}),
        "supported_long_pairs": int(np.count_nonzero(np.triu(result.support, 24) >= MIN_SUPPORT)),
    }
    return result, provenance
