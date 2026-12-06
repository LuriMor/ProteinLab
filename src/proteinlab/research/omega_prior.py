"""Opt-in trans peptide strain prior from the pinned Berkholz omega-CDL table."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import degrees, fsum, isfinite, pi, radians, remainder, tau
from pathlib import Path
from types import MappingProxyType

from proteinlab.engine.contracts import RESIDUES, normalize_sequence
from proteinlab.engine.geometry import Torsions

OMEGA_PRIOR_VERSION = "omega-cdl-1.3.1-centered-trans-v1"
OMEGA_SOURCE_SHA256 = "edf5351a58cad71fc81a5b9f797ce15a148e51554d69ffc66c76d008b35d3ee7"
MAX_TRANS_DEVIATION = radians(30)
SIGMA_FLOOR_RADIANS = radians(3)
_TRANS_TOLERANCE = 1e-10
_GRID = range(-180, 180, 10)
_CONTEXTS = (
    "All",
    *(
        f"{family}_{context}"
        for family in ("Gly", "Pro", "IleVal", "NonPGIV", "All")
        for context in ("nonxpro", "xpro")
    ),
)
_FAMILIES = {"G": "Gly", "P": "Pro", "I": "IleVal", "V": "IleVal"}


@dataclass(frozen=True, slots=True)
class OmegaDistribution:
    """Conditional trans mode and standard deviation in radians."""

    mean_radians: float
    source_sigma_radians: float
    context: str
    support: str
    minimum_source_count: int

    @property
    def sigma_radians(self) -> float:
        return max(SIGMA_FLOOR_RADIANS, self.source_sigma_radians)

    def cost(self, omega: float) -> float:
        """Return half the squared circular z score in reduced units."""
        if not isfinite(omega):
            raise ValueError("Omega prior needs a finite trans angle")
        deviation = remainder(omega - pi, tau)
        if abs(deviation) > MAX_TRANS_DEVIATION + _TRANS_TOLERANCE:
            raise ValueError("Omega prior supports only angles within 30 degrees of trans")
        difference = deviation - (self.mean_radians - pi)
        return 0.5 * (difference / self.sigma_radians) ** 2


@dataclass(frozen=True, slots=True)
class _OmegaBin:
    mean_radians: float
    sigma_radians: float
    method: str
    count: int


def _axis(angle: float) -> tuple[tuple[int, float], tuple[int, float]]:
    coordinate = (degrees(remainder(angle, tau)) + 180) % 360 / 10
    # A literal grid angle can acquire a tiny fractional weight in conversion
    # from radians. Preserve the source bin and its provenance at a grid node.
    nearest = round(coordinate)
    if abs(coordinate - nearest) <= 1e-12:
        coordinate = nearest % len(_GRID)
    first = int(coordinate)
    weight = coordinate - first
    return ((first, 1 - weight), ((first + 1) % len(_GRID), weight))


@dataclass(frozen=True, slots=True)
class OmegaPrior:
    source_sha256: str
    _bins: Mapping[str, tuple[_OmegaBin, ...]]

    def distribution(
        self, previous: str, current: str, phi: float, previous_psi: float
    ) -> OmegaDistribution:
        """Look up incoming omega using phi at i and psi at i-1, in radians."""
        if previous not in RESIDUES or current not in RESIDUES:
            raise ValueError("Omega prior needs standard residue codes for both bond partners")
        if not isfinite(phi) or not isfinite(previous_psi):
            raise ValueError("Omega prior needs finite phi and preceding psi")
        family = _FAMILIES.get(previous, "NonPGIV")
        context = f"{family}_{'xpro' if current == 'P' else 'nonxpro'}"
        grid = self._bins[context]
        phi_axis, psi_axis = _axis(phi), _axis(previous_psi)
        samples = tuple(
            (grid[x * len(_GRID) + y], wx * wy)
            for x, wx in phi_axis
            for y, wy in psi_axis
            if wx * wy > 0
        )
        methods = {sample.method for sample, _ in samples}
        return OmegaDistribution(
            mean_radians=fsum(sample.mean_radians * weight for sample, weight in samples),
            source_sigma_radians=fsum(sample.sigma_radians * weight for sample, weight in samples),
            context=context,
            support=next(iter(methods)) if len(methods) == 1 else "mixed",
            minimum_source_count=min(sample.count for sample, _ in samples),
        )

    def score(self, sequence: str, torsions: Torsions) -> float:
        """Sum the centered trans-omega cost over all incoming peptide bonds."""
        sequence = normalize_sequence(sequence)
        if any(
            len(values) != len(sequence) for values in (torsions.phi, torsions.psi, torsions.omega)
        ):
            raise ValueError("Omega prior torsions must match the sequence length")
        if torsions.omega[0] is not None:
            raise ValueError("First residue has no incoming omega")
        costs = []
        for previous, current, phi, psi, omega in zip(
            sequence[:-1],
            sequence[1:],
            torsions.phi[1:],
            torsions.psi[:-1],
            torsions.omega[1:],
            strict=True,
        ):
            if phi is None or psi is None or omega is None:
                raise ValueError("Missing torsion for an incoming peptide bond")
            costs.append(self.distribution(previous, current, phi, psi).cost(omega))
        return fsum(costs)


def load_omega_prior(path: Path | str) -> OmegaPrior:
    """Read the pinned v1.3.1 author text from an explicitly supplied local file."""
    payload = Path(path).read_bytes()
    digest = sha256(payload).hexdigest()
    if digest != OMEGA_SOURCE_SHA256:
        raise ValueError("Omega CDL source checksum differs from the pinned official v1.3.1")
    lines = payload.decode().splitlines()
    if "@ Version 1.3.1" not in lines or "@ Format 1.0" not in lines:
        raise ValueError("Unsupported Omega CDL version or format")
    groups = {context: {} for context in _CONTEXTS}
    for line in lines:
        if not line.strip() or line.startswith(("#", "@")):
            continue
        context, phi, psi, method, count, mean, sigma = line.split()
        x, y, count = int(phi), int(psi), int(count)
        mean, sigma = float(mean), float(sigma)
        if (
            context not in groups
            or x not in _GRID
            or y not in _GRID
            or (x, y) in groups[context]
            or method not in ("B", "I")
            or count < 3
            or not 90 < mean < 270
            or not (isfinite(sigma) and sigma > 0)
        ):
            raise ValueError("Invalid or duplicate Omega CDL bin")
        groups[context][x, y] = _OmegaBin(radians(mean), radians(sigma), method, count)
    if any(len(grid) != len(_GRID) ** 2 for grid in groups.values()):
        raise ValueError("Incomplete Omega CDL context grid")
    ordered = {
        context: tuple(grid[x, y] for x in _GRID for y in _GRID) for context, grid in groups.items()
    }
    return OmegaPrior(digest, MappingProxyType(ordered))
