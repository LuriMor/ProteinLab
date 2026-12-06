"""Nominal fragment-trial ceilings from Rosetta 3.15 ClassicAbinitio."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True, slots=True)
class RosettaCycleBlock:
    stage: str
    weights: str
    fragment_length: int
    maximum_trials: int
    smooth_fragment_move: bool = False


@dataclass(slots=True)
class RosettaBlockTemperature:
    """Default ClassicAbinitio Monte Carlo temperature for one block.

    Construct a new state when the scorefunction is reset at a block boundary.
    The first stage holds its initial temperature. The remaining stages use
    MonteCarlo's rejection counter and quench on acceptance.
    """

    block: RosettaCycleBlock
    temperature: float = field(init=False, default=2.0)
    _rejections: int = field(init=False, default=0, repr=False)

    def observe(self, accepted: bool) -> None:
        """Apply the observed trial outcome to the next trial's temperature."""
        if self.block.stage == "I":
            return
        if accepted:
            self.temperature = 2.0
            self._rejections = 0
        elif self._rejections == 150:
            self.temperature = min(self.temperature + 1.0, 20.0)
            self._rejections = 0
        else:
            self._rejections += 1


def rosetta_stage_one_complete(
    initial_phi_psi: Sequence[tuple[float, float]],
    current_phi_psi: Sequence[tuple[float, float]],
    insertion_positions: Sequence[int],
) -> bool:
    """Check Stage I using raw Rosetta pose φ/ψ and one-based movable positions.

    Both angles must differ from the starting pose at each applicable position.
    Rosetta pose torsion values can include a stored terminal scalar, so this
    check takes pose-level data instead of ProteinLab's Cartesian terminal mask.
    """
    length = len(initial_phi_psi)
    if length != len(current_phi_psi):
        raise ValueError("Rosetta stage-one pose lengths differ")
    if any(not 1 <= position <= length for position in insertion_positions):
        raise ValueError("Rosetta insertion position is outside the pose")
    for position in insertion_positions:
        initial_phi, initial_psi = initial_phi_psi[position - 1]
        current_phi, current_psi = current_phi_psi[position - 1]
        if current_phi == initial_phi or current_psi == initial_psi:
            return False
    return True


def rosetta_classic_cycle_plan(increase_cycles: float = 1.0) -> tuple[RosettaCycleBlock, ...]:
    """Baseline four-stage block ceilings, before early termination and other flags."""
    if isinstance(increase_cycles, bool) or not isfinite(increase_cycles) or increase_cycles <= 0:
        raise ValueError("Cycle scale must be finite and positive")
    base = int(2000 * increase_cycles)
    final = int(4000 * increase_cycles)
    stage_three = (
        "score5",
        "score2",
        "score5",
        "score2",
        "score5",
        "score2",
        "score5",
        "score2",
        "score2",
        "score2",
    )
    return (
        RosettaCycleBlock("I", "score0", 9, base),
        RosettaCycleBlock("II", "score1", 9, base),
        *(RosettaCycleBlock("III", weights, 9, base) for weights in stage_three),
        RosettaCycleBlock("IV", "score3", 3, final),
        RosettaCycleBlock("IV", "score3", 3, final, smooth_fragment_move=True),
        RosettaCycleBlock("IV", "score3", 3, final, smooth_fragment_move=True),
    )
