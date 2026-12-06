"""Fixed-budget successive refinement of distinct registered strand hypotheses."""

from collections.abc import Sequence
from dataclasses import dataclass

from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.geometry import BackboneModel
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_linker import (
    DockingResult,
    LinkerObjective,
    StrandPrecursor,
    optimize_linker,
)

PROBE_LIMIT = 12
PROBE_BUDGET = ExecutionBudget(max_evaluations=8, max_wall_ms=10000)
FINALIST_LIMIT = 3
FINALIST_BUDGET = ExecutionBudget(max_evaluations=32, max_wall_ms=10000)


def coverage_shortlist(ranked: Sequence[StrandPrecursor]) -> tuple[StrandPrecursor, ...]:
    """Allocate three seats to each linker-span band, with local register suppression."""
    result = []

    def fill(eligible, target):
        for item in eligible:
            if len(result) >= target:
                break
            if not any(
                item.pair.polarity == kept.pair.polarity
                and abs(item.pair.left - kept.pair.left) <= 2
                and abs(item.pair.right - kept.pair.right) <= 2
                for kept in result
            ):
                result.append(item)

    for lower, upper in ((3, 6), (6, 10), (10, 16), (16, float("inf"))):
        eligible = (
            item for item in ranked if lower <= item.pair.right - item.pair.left - 3 < upper
        )
        fill(eligible, len(result) + 3)
    fill(ranked, PROBE_LIMIT)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class StrandProbe:
    precursor: StrandPrecursor
    initial: BackboneModel
    result: DockingResult
    fixed_clashes: int


@dataclass(frozen=True, slots=True)
class StrandFinalist:
    probe: StrandProbe
    result: DockingResult


def probe_and_promote(
    precursors: Sequence[tuple[StrandPrecursor, BackboneModel]],
) -> tuple[tuple[StrandProbe, ...], tuple[StrandFinalist, ...]]:
    """Evaluate a fixed shortlist, then restart on up to three existing objectives."""
    objectives = []
    probes = []
    for precursor, start in precursors[:PROBE_LIMIT]:
        objective = LinkerObjective(start, precursor.pair, directional=True)
        result = optimize_linker(objective, budget=PROBE_BUDGET)
        objectives.append(objective)
        probes.append(
            StrandProbe(precursor, start, result, immutable_intersection_count(result.model))
        )
    promoted = sorted(
        (index for index, probe in enumerate(probes) if probe.result.loss is not None),
        key=lambda index: (probes[index].fixed_clashes, probes[index].result.loss, index),
    )[:FINALIST_LIMIT]
    final = tuple(
        StrandFinalist(
            probes[index],
            optimize_linker(
                objectives[index], budget=FINALIST_BUDGET, previous=probes[index].result
            ),
        )
        for index in promoted
    )
    return tuple(probes), final
