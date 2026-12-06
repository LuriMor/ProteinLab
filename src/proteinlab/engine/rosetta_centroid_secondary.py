"""Classic Rosetta secondary-structure terms for fixed, single-chain poses."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from math import acos, atan2, degrees, log
from operator import index
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

ROSETTA_HS_COUNTS_SHA256 = "b48d40d8d820848090cdeb01f0696548d2ba72189838abea7743155d2b486ec5"
ROSETTA_SS_COUNTS_SHA256 = "7f3600229dd5eb5a1feba3137ef440661107616b6a2798d1dab48f6e2daacda0"
ROSETTA_RSIGMA_SHA256 = "e75967c03626cd4c6a28046b14239b8707b16eeb97b25b65bd778b9b35ac9e23"
_ANGLE_BINS = 36
_DIMENSION = (3, _ANGLE_BINS, _ANGLE_BINS)  # separation, theta, phi in the file
_PSEUDOCOUNT = float(np.float32(100) * np.float32(0.000001))
_SHEET_PENALTIES = (1.87, 0.61, 0.74, 0.17)
_REGISTER_BINS = (12, 18, 2, 2)
_CARBONYL_RECIPROCAL = float(np.float32(1) / np.float32(1.231015))
_DOT_BOUNDS = (0.33, 0.66, 1.00, 1.33, 1.60, 1.80, 2.00)
_DOT_BINS = (0, 1, 2, 3, 4, 5, 4, 0)
_DOT_COUNTS = (1, 48, 368, 2378, 7141, 8904)
_DOT_REFERENCE = (5596, 16581, 27823, 27823, 16581, 5596)
_DOT_SCORE = tuple(
    log(ref / sum(_DOT_REFERENCE)) - log(count / sum(_DOT_COUNTS))
    for count, ref in zip(_DOT_COUNTS, _DOT_REFERENCE, strict=True)
)
# ObjexxFCL's first index varies fastest. ssdist(1,2) is flat entry five.
_DISTANCE_BONUS = -1.6408


@dataclass(frozen=True, slots=True)
class RosettaStrandRegisterTables:
    angular: NDArray[np.float64]
    register: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RosettaStrandPairScore:
    score: float
    favorable_pairs: int
    retained_pairs: int
    nonlocal_bonus_pairs: int
    conflicting_score_tie: bool


@dataclass(frozen=True, slots=True)
class _StrandPair:
    first: int
    second: int
    first_strand: int
    second_strand: int
    gap: int
    first_sign: int
    second_sign: int
    angle_score: float
    dot_score: float
    distance: float
    sigma: float


def load_rosetta_helix_strand_table(path: str | Path) -> NDArray[np.float64]:
    """Normalize the release-pinned centroid counts into separation/phi/theta bins."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != ROSETTA_HS_COUNTS_SHA256:
        raise ValueError("Helix-strand counts differ from Rosetta 3.7/3.15")
    return _angular_energies(np.array([float(line) for line in raw.splitlines()]))


def _angular_energies(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    counts = counts.reshape(_DIMENSION)
    counts = counts.transpose(0, 2, 1) + _PSEUDOCOUNT
    # The original accumulates each layer in phi-major, theta-minor order.
    background = log(1.0 / (_ANGLE_BINS * _ANGLE_BINS))
    for layer in counts:
        total = sum(layer.ravel().tolist())
        for phi_row in layer:
            for theta, count in enumerate(phi_row):
                phi_row[theta] = background - log(count / total)
    counts.flags.writeable = False
    return counts


def load_rosetta_strand_register_tables(
    angular_path: str | Path, register_path: str | Path
) -> RosettaStrandRegisterTables:
    """Read the default release-pinned strand angles and signed register scores."""
    raw_angular = Path(angular_path).read_bytes()
    raw_register = Path(register_path).read_bytes()
    if sha256(raw_angular).hexdigest() != ROSETTA_SS_COUNTS_SHA256:
        raise ValueError("Strand-strand counts differ from Rosetta 3.7/3.15")
    if sha256(raw_register).hexdigest() != ROSETTA_RSIGMA_SHA256:
        raise ValueError("Strand register scores differ from Rosetta 3.7/3.15")
    # The source rewinds after reading the first layer, reusing it in band two.
    layers = np.array([float(line) for line in raw_angular.splitlines()]).reshape(2, -1)
    angular = _angular_energies(layers[[0, 0, 1]])
    register = np.full(_REGISTER_BINS, np.nan)
    for line in raw_register.splitlines():
        if line and not line.startswith(b"/"):
            *bins, score = line.split()
            key = tuple(int(value) - 1 for value in bins)
            register[key] = float(score)
    if not np.isfinite(register).all():
        raise ValueError("Incomplete Rosetta strand register table")
    register.flags.writeable = False
    return RosettaStrandRegisterTables(angular, register)


def _dimer_bounds(labels: str) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[int, int]]]:
    helices, strands = {}, {}
    first = 0
    for label, run in groupby(labels):
        stop = first + sum(1 for _ in run)
        bounds = max(0, first - 1), min(len(labels) - 1, stop)
        if label == "H":
            helices.update((pos, bounds) for pos in range(first + 1, stop - 2))
        elif label == "E":
            strands.update((pos, bounds) for pos in range(first, stop - 1))
        first = stop
    return helices, strands


def _unit_or_zero(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    length = float(np.linalg.norm(vector))
    return vector / length if length else np.zeros(3)


def _angle_bins(first_axis, second_axis, displacement) -> tuple[int, int]:
    z = _unit_or_zero(first_axis)
    y = _unit_or_zero(np.cross(z, displacement))
    x = _unit_or_zero(np.cross(y, z))
    along_x, along_y, along_z = (float(axis @ second_axis) for axis in (x, y, z))
    length = float(np.linalg.norm(second_axis))
    if length == 0:
        raise ValueError("Secondary-structure geometry has a zero-length strand dimer")
    # The source sets 200 degrees on either coordinate plane before wrapping.
    phi = degrees(atan2(along_y, along_x)) if along_x and along_y else -160.0
    theta = degrees(acos(max(-1.0, min(1.0, along_z / length))))
    return min(35, int((phi + 180.0) / 10.0)), min(35, int(theta / 5.0))


def _fixed_backbone(backbone: ArrayLike, labels: str) -> NDArray[np.float64]:
    xyz = np.asarray(backbone, dtype=np.float64)
    if not labels or xyz.shape != (len(labels), 4, 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite N/CA/C/O coordinates for each residue label")
    if set(labels) - {"H", "E", "L"}:
        raise ValueError("Rosetta centroid labels must be H, E or L")
    return xyz


def _adjacency(size: int, energy_edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    contacts = [[] for _ in range(size)]
    seen = set()
    for a, b in energy_edges:
        first, second = sorted((index(a), index(b)))
        if not 0 <= first < second < size or (first, second) in seen:
            raise ValueError("Expected each undirected energy-graph edge exactly once")
        seen.add((first, second))
        contacts[first].append(second)
        contacts[second].append(first)
    return contacts


def rosetta_centroid_helix_strand(
    backbone: ArrayLike,
    labels: str,
    energy_edges: Iterable[tuple[int, int]],
    table: ArrayLike,
) -> float:
    """Score fixed helix–strand contacts on an ordinary, unbroken centroid chain.

    Pass N/CA/C/O coordinates in Å, the pose's explicit H/E/L labels and its
    undirected Rosetta energy graph (each edge once, zero-based, in source
    traversal order). The active score methods determine the graph radius.
    """
    xyz = _fixed_backbone(backbone, labels)
    values = np.asarray(table, dtype=np.float64)
    if values.shape != _DIMENSION or not np.isfinite(values).all():
        raise ValueError("Invalid Rosetta helix-strand energy table")
    contacts = _adjacency(len(labels), energy_edges)

    helices, strands = _dimer_bounds(labels)
    score = 0.0
    for helix, (h_left, h_right) in helices.items():
        common = (
            (xyz[helix - 1, 1] + xyz[helix - 1, 2])
            + (xyz[helix, 0] + xyz[helix, 1] + xyz[helix, 2])
            + (xyz[helix + 1, 0] + xyz[helix + 1, 1] + xyz[helix + 1, 2])
            + (xyz[helix + 2, 0] + xyz[helix + 2, 1])
        )
        h_n = (common + xyz[helix - 1, 0]) * (1 / 11)
        h_c = (common + xyz[helix + 2, 2]) * (1 / 11)
        h_mid = (h_n + h_c) / 2
        for strand in contacts[helix]:
            if strand not in strands:
                continue
            s_n, s_c = xyz[strand, 0], xyz[strand + 1, 2]
            s_mid = (s_n + s_c) / 2
            displacement = s_mid - h_mid
            if np.linalg.norm(displacement) > 12.0:
                continue
            phi, theta = _angle_bins(h_c - h_mid, s_c - s_mid, displacement)
            s_left, s_right = strands[strand]
            separation = 1 + min(abs(s_right - h_left), abs(h_right - s_left))
            band = int(separation >= 2) + int(separation > 10)
            score += float(values[band, phi, theta])
    return 0.090 * score


def rosetta_centroid_sheet(strand_count: int, strand_links: Iterable[tuple[int, int]]) -> float:
    """Score sheet sizes given the final strand neighbor graph (zero-based)."""
    count = index(strand_count)
    if count < 0:
        raise ValueError("Strand count cannot be negative")
    components = [{strand} for strand in range(count)]
    for a, b in strand_links:
        first, second = index(a), index(b)
        if not (0 <= first < count and 0 <= second < count):
            raise ValueError("Sheet link references an absent strand")
        left, right = components[first], components[second]
        if left is not right:
            left.update(right)
            for strand in right:
                components[strand] = left
    return 2.019 * sum(
        _SHEET_PENALTIES[min(4, len(component)) - 1]
        for strand, component in enumerate(components)
        if strand == min(component)
    )


def rosetta_centroid_sheet_from_pose(
    backbone: ArrayLike, labels: str, energy_edges: Iterable[tuple[int, int]]
) -> float:
    """Score sheets with the default 6.5 Å strand cutoff and source neighbor bookkeeping.

    The 5.5 Å neighbor test depends on the graph and dimer midpoints, independent
    of phi/theta, carbonyl orientation and the selection of favorable score pairs.
    The supplied energy edges must preserve the source traversal order.
    """
    xyz = _fixed_backbone(backbone, labels)
    contacts = _adjacency(len(labels), energy_edges)
    _, dimers = _dimer_bounds(labels)
    starts = dict.fromkeys(bounds[0] for bounds in dimers.values())
    strand_ids = {start: i for i, start in enumerate(starts)}
    strand = {dimer: strand_ids[bounds[0]] for dimer, bounds in dimers.items()}
    midpoint = {dimer: (xyz[dimer, 0] + xyz[dimer + 1, 2]) / 2 for dimer in dimers}
    neighbors: dict[int, list[int]] = {dimer: [] for dimer in dimers}

    def record(first: int, second: int) -> None:
        slots = neighbors[first]
        if not slots:
            slots.append(second)
        elif strand[slots[0]] != strand[second]:
            slots[1:] = [second]

    for first in dimers:
        for second in contacts[first]:
            if second <= first or second not in dimers or strand[first] == strand[second]:
                continue
            if np.linalg.norm(midpoint[first] - midpoint[second]) <= 5.5:
                record(first, second)
                if second not in neighbors[first]:
                    record(second, first)

    links = ((strand[first], strand[second]) for first in dimers for second in neighbors[first])
    return rosetta_centroid_sheet(len(strand_ids), links)


def _register_score(
    table, distance: float, sigma: float, first_sign: int, second_sign: int, favorable_dot: bool
) -> float:
    if (
        (first_sign, second_sign) == (1, 1)
        and 70 < sigma < 110
        or (first_sign, second_sign) == (1, 2)
        and (sigma < 75 or sigma > 95)
        or (first_sign, second_sign) == (2, 1)
        and (sigma < 90 or sigma > 110)
        or (first_sign, second_sign) == (2, 2)
        and 80 < sigma < 120
    ):
        return 0.0
    distance_bin = int((max(3.5, min(distance, 6.4)) - 3.5) / 0.25)
    sigma_bin = int(sigma / 10)
    # The original inverts the signs when looking up the parameter table.
    value = float(table[distance_bin, sigma_bin, 2 - first_sign, 2 - second_sign])
    return value if value > 0 or favorable_dot else 0.0


def _favorable_angular_pairs(
    backbone: ArrayLike,
    labels: str,
    energy_edges: Iterable[tuple[int, int]],
    angular: NDArray[np.float64],
) -> Iterator[_StrandPair]:
    xyz = _fixed_backbone(backbone, labels)
    contacts = _adjacency(len(labels), energy_edges)
    _, dimers = _dimer_bounds(labels)
    midpoint = {dimer: (xyz[dimer, 0] + xyz[dimer + 1, 2]) / 2 for dimer in dimers}
    carbonyl = _CARBONYL_RECIPROCAL * (xyz[:, 3] - xyz[:, 2])
    for first, (left, right) in dimers.items():
        for second in contacts[first]:
            if second <= first or second not in dimers or left == dimers[second][0]:
                continue
            displacement = midpoint[second] - midpoint[first]
            distance = float(np.linalg.norm(displacement))
            if distance >= 6.5:
                continue
            axis = xyz[first + 1, 2] - midpoint[first]
            second_axis = xyz[second + 1, 2] - midpoint[second]
            axis_length = float(np.linalg.norm(axis))
            if not distance or not axis_length:
                raise ValueError("Strand register geometry has a zero-length axis or displacement")
            phi, theta = _angle_bins(axis, second_axis, displacement)
            second_left = dimers[second][0]
            gap = abs(second_left - right)
            separation = gap + 1
            band = int(separation >= 2) + int(separation > 10)
            angle_score = float(angular[band, phi, theta])
            if angle_score >= 0:
                continue
            direction = displacement / distance
            dot_first = carbonyl[first : first + 2] @ direction
            dot_second = carbonyl[second : second + 2] @ direction
            first_sign = 2 if dot_first[0] > dot_first[1] else 1
            second_sign = 2 if dot_second[0] < dot_second[1] else 1
            dp = 0.5 * float(np.abs(dot_first).sum()) + 0.5 * float(np.abs(dot_second).sum())
            dot_bin = _DOT_BINS[np.searchsorted(_DOT_BOUNDS, dp, side="left")]
            cosine = float((axis / axis_length) @ direction)
            sigma = min(179.0, degrees(acos(max(-1.0, min(1.0, cosine)))))
            yield _StrandPair(
                first,
                second,
                left,
                second_left,
                gap,
                first_sign,
                second_sign,
                angle_score,
                _DOT_SCORE[dot_bin],
                distance,
                sigma,
            )


def rosetta_centroid_strand_register(
    backbone: ArrayLike,
    labels: str,
    energy_edges: Iterable[tuple[int, int]],
    tables: RosettaStrandRegisterTables,
) -> float:
    """Evaluate default `rsigma` for fixed ordinary, unbroken centroid poses.

    Use the same coordinate and energy-graph convention as `hs_pair`.
    Inclusion depends on the angular score and carbonyl orientation. The
    `ss_pair` dimer competition and its stage-specific weights are separate.
    """
    score = 0.0
    for pair in _favorable_angular_pairs(backbone, labels, energy_edges, tables.angular):
        score += _register_score(
            tables.register,
            pair.distance,
            pair.sigma,
            pair.first_sign,
            pair.second_sign,
            pair.dot_score < 0,
        )
    return 0.1 * score


def rosetta_centroid_strand_pairs(
    backbone: ArrayLike,
    labels: str,
    energy_edges: Iterable[tuple[int, int]],
    tables: RosettaStrandRegisterTables,
    *,
    distance_bonus: bool,
    minimum_separation: int,
) -> RosettaStrandPairScore:
    """Evaluate `ss_pair` on fixed default ClassicAbinitio centroid poses.

    These two options come from the stage's STRAND_STRAND_WEIGHTS entry.
    Equal energies use supplied graph order; possible order-sensitive ties
    are reported because the source's std::sort is unstable.
    """
    cutoff = index(minimum_separation)
    if not isinstance(distance_bonus, bool) or cutoff < 0:
        raise ValueError("Invalid strand-pair weight options")
    candidates = []
    score = 0.0
    for pair in _favorable_angular_pairs(backbone, labels, energy_edges, tables.angular):
        if pair.second - pair.first < cutoff:
            continue
        energy = pair.angle_score + (_DISTANCE_BONUS if distance_bonus else 0.0)
        energy += pair.dot_score
        if energy < 0:
            assignments = (
                ((pair.first, pair.first_sign), pair.second_strand),
                ((pair.second, pair.second_sign), pair.first_strand),
            )
            bonus = pair.second - pair.first > 11 and pair.gap > 8
            candidates.append((energy, assignments, bonus))
        else:
            score += energy

    candidates.sort(key=lambda choice: choice[0])
    claimed = {}
    retained = bonus_pairs = 0
    conflicting_tie = False
    for energy, group in groupby(candidates, key=lambda choice: choice[0]):
        tied_claims = {}
        for _, assignments, bonus in group:
            if any(claimed.get(side, strand) != strand for side, strand in assignments):
                continue
            if any(tied_claims.get(side, strand) != strand for side, strand in assignments):
                conflicting_tie = True
                continue
            tied_claims.update(assignments)
            retained += 1
            score += energy
            if bonus:
                score -= 0.2
                bonus_pairs += 1
        claimed.update(tied_claims)
    return RosettaStrandPairScore(
        score * (0.498 * 0.75), len(candidates), retained, bonus_pairs, conflicting_tie
    )
