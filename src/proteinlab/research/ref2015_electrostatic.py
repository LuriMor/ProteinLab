"""Radial fa_elec kernel for the default Rosetta 3.15 REF2015 options.

The caller supplies assigned atomic charges and the connectivity weight for
each eligible atom pair. This module only reproduces the radial pair energy.
"""

from math import exp, isfinite

_COULOMB = 322.0637
_CORE_DIELECTRIC = 6.0
_SOLVENT_DIELECTRIC = 80.0
_DIELECTRIC_RATE = 0.4
_MINIMUM = 1.6
_CUTOFF = 5.5
_SHORT_START = _MINIMUM - 0.25
_SHORT_END = _MINIMUM + 0.25
_LONG_START = _CUTOFF - 1.0


def _dielectric(distance: float) -> float:
    x = distance * _DIELECTRIC_RATE
    return _SOLVENT_DIELECTRIC - (_SOLVENT_DIELECTRIC - _CORE_DIELECTRIC) * (
        1 + x + x * x / 2
    ) * exp(-x)


def _inverse_dielectric_distance(distance: float) -> float:
    return 1.0 / (distance * _dielectric(distance))


def _unshifted_slope(distance: float) -> float:
    x = distance * _DIELECTRIC_RATE
    dielectric = _dielectric(distance)
    dielectric_slope = (
        (_SOLVENT_DIELECTRIC - _CORE_DIELECTRIC) * _DIELECTRIC_RATE * x * x * exp(-x) / 2
    )
    return -_COULOMB * (dielectric + distance * dielectric_slope) / (distance * dielectric) ** 2


def _bridge(
    distance: float,
    lower: float,
    upper: float,
    start: float,
    end: float,
    start_slope: float,
    end_slope: float,
) -> float:
    """Single cubic segment with the reference spline's endpoint conditions."""
    width = upper - lower
    t = (distance - lower) / width
    return (1 - t) ** 2 * ((1 + 2 * t) * start + t * width * start_slope) + t**2 * (
        (3 - 2 * t) * end + (t - 1) * width * end_slope
    )


_CUTOFF_SHIFT = _inverse_dielectric_distance(_CUTOFF)


def _shifted_energy(distance: float) -> float:
    return _COULOMB * (_inverse_dielectric_distance(distance) - _CUTOFF_SHIFT)


_SHORT_CONSTANT = _shifted_energy(_MINIMUM)
_SHORT_VALUE = _shifted_energy(_SHORT_END)
_SHORT_SLOPE = _unshifted_slope(_SHORT_END)
_LONG_VALUE = _shifted_energy(_LONG_START)
_LONG_SLOPE = _unshifted_slope(_LONG_START)


def ref2015_electrostatic_pair(
    distance_angstrom: float, charge_product_e2: float, *, connectivity_weight: float = 1.0
) -> float:
    """Return one connectivity-weighted REF2015 fa_elec contribution.

    Uses the release's default sigmoid (D=80, D0=6, S=0.4 Å⁻¹), its short
    plateau, and its two smooth joins. The result precedes scorefunction
    weighting and uses Rosetta's Coulomb coefficient in kcal/mol units.
    """
    distance = distance_angstrom
    if not isfinite(distance) or distance < 0:
        raise ValueError("Atom-pair distance must be finite and nonnegative")
    if not isfinite(charge_product_e2) or not 0 <= connectivity_weight <= 1:
        raise ValueError("Charge product and connectivity weight must be valid")
    if distance < _SHORT_START:
        energy = _SHORT_CONSTANT
    elif distance < _SHORT_END:
        energy = _bridge(
            distance, _SHORT_START, _SHORT_END, _SHORT_CONSTANT, _SHORT_VALUE, 0, _SHORT_SLOPE
        )
    elif distance <= _LONG_START:
        energy = _shifted_energy(distance)
    elif distance < _CUTOFF:
        energy = _bridge(distance, _LONG_START, _CUTOFF, _LONG_VALUE, 0, _LONG_SLOPE, 0)
    else:
        return 0.0
    return connectivity_weight * charge_product_e2 * energy
