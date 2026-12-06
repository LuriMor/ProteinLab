"""Length-dependent replica schedule reported by Xu and Zhang (2012)."""

from dataclasses import dataclass
from math import exp, fsum, sqrt

QUARK_REPLICAS = 40
QUARK_CYCLES = 200
QUARK_MOVE_PERCENTAGES = (5, 5, 21, 10, 34, 5, 5, 5, 2, 5, 3)


@dataclass(frozen=True, slots=True)
class QuarkSchedule:
    temperatures: tuple[float, ...]
    nominal_local_trials_per_replica: float
    nominal_cycles: int = QUARK_CYCLES
    independent_simulations: int = 10
    retained_decoys: int = 5000
    retention_cycles: int = 150
    retention_cold_replicas: int = 10


def quark_2012_schedule(length: int) -> QuarkSchedule:
    """Return equation 15 in the engine's cold-to-hot slot order.

    The trial count is the published real-valued expression. A caller needs
    an integer-conversion policy and the original energy-convergence rule
    before using these values as actual run limits.
    """
    if type(length) is not int or length < 1:
        raise ValueError("The QUARK schedule requires a positive integer sequence length")
    hot = 2.4 + 0.016 * length
    cold = 0.6 + 0.00067 * length
    ratio = cold / hot
    intervals = QUARK_REPLICAS - 1
    temperatures = (
        cold,
        *(hot * ratio ** (i / intervals) for i in range(intervals - 1, 0, -1)),
        hot,
    )
    return QuarkSchedule(temperatures, 30 * sqrt(length))


def quark_2012_fragment_length_probabilities(cycle: int) -> tuple[float, ...]:
    """Equation 14 for the conditional M5 choice over lengths 1 through 20."""
    if type(cycle) is not int or not 1 <= cycle <= QUARK_CYCLES:
        raise ValueError("The fragment-length schedule covers QUARK cycles 1 through 200")
    center = 20.0 - 0.1 * cycle
    weights = tuple(exp(-((length - center) ** 2) / 9.0) for length in range(1, 21))
    total = fsum(weights)
    return tuple(weight / total for weight in weights)
