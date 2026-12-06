"""Explicit experimental trans-CDL geometry from the pinned author-distributed table."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from math import cos, degrees, floor, fsum, isfinite
from pathlib import Path
from types import MappingProxyType

import numpy as np
from Bio.PDB.vectors import Vector, calc_angle

from proteinlab.engine.geometry import (
    BackboneModel,
    BackboneParameters,
    Torsions,
    backbone_parameters,
)

CDL_SOURCE_SHA256 = "73bf1f0fc5a5e94bf74d889b4c108eecc3a36adaa4eecdee28e3c7a2527624a5"
CDL_VERSION = "cdl-1.2.1-bilinear-trans-fixed-terminal-cis-v1"
COLUMNS = ("CNA", "NAB", "NAC", "BAC", "ACO", "ACN", "OCN", "CN", "NA", "AB", "AC", "CO")
GROUPS = tuple(
    f"{kind}_{context}"
    for kind in ("NonPGIV", "IleVal", "Gly", "Pro")
    for context in ("nonxpro", "xpro")
)
COLUMN = {name: i for i, name in enumerate(COLUMNS)}


@dataclass(frozen=True, slots=True)
class CDLRow:
    method: str
    count: int
    means: tuple[float, ...]
    deviations: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CDLObservation:
    residue_index: int
    group: str
    policy: str
    # (phi-bin, psi-bin, interpolation weight, source B/I, count)
    bins: tuple[tuple[int, int, float, str, int], ...]
    means: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class BackboneCDL:
    source_sha256: str
    rows: Mapping[str, tuple[CDLRow, ...]]

    @property
    def geometry_version(self) -> str:
        return f"{CDL_VERSION}:{self.source_sha256}"

    def lookup(self, group: str, phi: float, psi: float) -> tuple[tuple[float, ...], tuple]:
        """Periodic bilinear source means, retaining the source's sparse I fallback."""
        if group not in self.rows or not isfinite(phi) or not isfinite(psi):
            raise ValueError("CDL lookup needs a known context and finite radian torsions")
        x, y = ((degrees(v) + 180) % 360 / 10 for v in (phi, psi))
        i, j = floor(x), floor(y)
        fx, fy = x - i, y - j
        samples = []
        for a, b, w in (
            (i, j, (1 - fx) * (1 - fy)),
            (i + 1, j, fx * (1 - fy)),
            (i, j + 1, (1 - fx) * fy),
            (i + 1, j + 1, fx * fy),
        ):
            if w == 0:
                continue
            a, b = a % 36, b % 36
            row = self.rows[group][a * 36 + b]
            samples.append((a, b, w, row))
        means = tuple(fsum(w * row.means[k] for _, _, w, row in samples) for k in range(12))
        bins = tuple(
            (a * 10 - 180, b * 10 - 180, w, row.method, row.count) for a, b, w, row in samples
        )
        return means, bins

    def observations(self, sequence: str, angles: Torsions) -> tuple[CDLObservation, ...]:
        output = []
        for i, code in enumerate(sequence):
            kind = (
                "Gly"
                if code == "G"
                else "Pro"
                if code == "P"
                else "IleVal"
                if code in "IV"
                else "NonPGIV"
            )
            group = f"{kind}_{'xpro' if i + 1 < len(sequence) and sequence[i + 1] == 'P' else 'nonxpro'}"
            phi, psi = angles.phi[i], angles.psi[i]
            if phi is None or psi is None:
                output.append(CDLObservation(i, group, "fixed_terminal", (), None))
                continue
            neighborhood = (angles.omega[i], angles.omega[i + 1] if i + 1 < len(sequence) else None)
            if any(v is not None and cos(v) >= 0 for v in neighborhood):
                output.append(CDLObservation(i, group, "fixed_cis_neighborhood", (), None))
                continue
            means, bins = self.lookup(group, phi, psi)
            methods = {b[3] for b in bins}
            policy = "cdl_B" if methods == {"B"} else "cdl_I" if methods == {"I"} else "cdl_BI"
            output.append(CDLObservation(i, group, policy, bins, means))
        return tuple(output)

    def parameters(self, sequence: str, angles: Torsions) -> tuple[BackboneParameters, ...]:
        observations = self.observations(sequence, angles)
        params = []
        for i, code in enumerate(sequence):
            base = backbone_parameters(code)
            source = observations[i].means
            if source is not None:
                base = replace(
                    base,
                    n_ca=source[COLUMN["NA"]],
                    ca_c=source[COLUMN["AC"]],
                    n_ca_c_deg=source[COLUMN["NAC"]],
                    c_o=source[COLUMN["CO"]],
                    ca_c_o_deg=source[COLUMN["ACO"]],
                    peptide_c_n=source[COLUMN["CN"]],
                    c_n_ca_deg=source[COLUMN["CNA"]],
                )
            # The builder stores ACN on the following residue's incoming link.
            previous = observations[i - 1].means if i else None
            if previous is not None:
                base = replace(base, ca_c_n_deg=previous[COLUMN["ACN"]])
            params.append(base)
        return tuple(params)


def load_backbone_cdl(path: Path | str, *, expected_sha256: str = CDL_SOURCE_SHA256) -> BackboneCDL:
    """Load the original author text from an explicit local path, never implicitly fetch."""
    payload = Path(path).read_bytes()
    digest = sha256(payload).hexdigest()
    if digest != expected_sha256 or digest != CDL_SOURCE_SHA256:
        raise ValueError("Backbone CDL source checksum differs from the pinned official v1.2.1")
    text = payload.decode()
    if "@ Version 1.2.1" not in text:
        raise ValueError("Unsupported backbone CDL version")
    rows = {group: {} for group in GROUPS}
    for line in text.splitlines():
        if not line or line[0] in "#@":
            continue
        fields = line.split()
        if len(fields) != 29:
            raise ValueError("Invalid backbone CDL source row")
        group, phi, psi, method, count = fields[:5]
        phi, psi, count = int(phi), int(psi), int(count)
        if (
            group not in rows
            or phi not in range(-180, 180, 10)
            or psi not in range(-180, 180, 10)
            or method not in ("B", "I")
            or count < 3
        ):
            raise ValueError("Invalid backbone CDL bin identity or support")
        values = tuple(map(float, fields[5:]))
        key = (phi, psi)
        if key in rows[group] or not all(isfinite(v) for v in values):
            raise ValueError("Duplicate or nonfinite backbone CDL data")
        rows[group][key] = CDLRow(method, count, values[::2], values[1::2])
    expected = {(p, q) for p in range(-180, 180, 10) for q in range(-180, 180, 10)}
    if any(set(values) != expected for values in rows.values()):
        raise ValueError("Incomplete backbone CDL context grid")
    ordered = {
        group: tuple(values[p, q] for p in range(-180, 180, 10) for q in range(-180, 180, 10))
        for group, values in rows.items()
    }
    return BackboneCDL(digest, MappingProxyType(ordered))


@dataclass(frozen=True, slots=True)
class CDLAudit:
    source_sha256: str
    observations: tuple[CDLObservation, ...]
    lengths_checked: int
    angles_checked: int
    max_bond_error_angstrom: float
    max_angle_error_degrees: float
    max_ocn_source_residual_degrees: float


def audit_backbone_cdl(model: BackboneModel) -> CDLAudit:
    """Measure lengths/angles with Bio.PDB, independently of builder primitives.

    OCN is reported separately: the independently estimated ACO/ACN/OCN means
    need not sum to360. Exact peptide planarity preserves source ACO and ACN.
    """
    library = model.geometry_library
    if library is None:
        raise ValueError("CDL audit requires explicit experimental geometry metadata")
    observations = library.observations(model.sequence, model.torsions)
    lengths = []
    angles = []
    ocn = []

    def angle(a, b, c):
        return degrees(calc_angle(Vector(a), Vector(b), Vector(c)))

    for i, code in enumerate(model.sequence):
        fixed = backbone_parameters(code)
        source = observations[i].means

        def expected(column, fallback, source=source):
            return fallback if source is None else source[COLUMN[column]]

        n, ca, c, o = model.coordinates[i]
        lengths.extend(
            (
                abs(float(np.linalg.norm(n - ca)) - expected("NA", fixed.n_ca)),
                abs(float(np.linalg.norm(ca - c)) - expected("AC", fixed.ca_c)),
                abs(float(np.linalg.norm(c - o)) - expected("CO", fixed.c_o)),
            )
        )
        angles.extend(
            (
                abs(angle(n, ca, c) - expected("NAC", fixed.n_ca_c_deg)),
                abs(angle(ca, c, o) - expected("ACO", fixed.ca_c_o_deg)),
            )
        )
        if i:
            previous_c = model.coordinates[i - 1, 2]
            lengths.append(
                abs(float(np.linalg.norm(previous_c - n)) - expected("CN", fixed.peptide_c_n))
            )
            angles.append(abs(angle(previous_c, n, ca) - expected("CNA", fixed.c_n_ca_deg)))
        if i + 1 < len(model.sequence):
            nn = model.coordinates[i + 1, 0]
            fallback = backbone_parameters(model.sequence[i + 1]).ca_c_n_deg
            angles.extend((abs(angle(ca, c, nn) - expected("ACN", fallback)),))
            if observations[i].means is not None:
                ocn.append(abs(angle(o, c, nn) - observations[i].means[COLUMN["OCN"]]))
    return CDLAudit(
        library.source_sha256,
        observations,
        len(lengths),
        len(angles),
        max(lengths, default=0),
        max(angles, default=0),
        max(ocn, default=0),
    )
