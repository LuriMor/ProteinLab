"""Choose the lowest-energy hard-clear backbone in a fixed diverse shortlist."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np

from proteinlab.engine.atomic import (
    _place_site,
    atomic_nonbonded_pairs,
    atomic_sites,
    audit_atomic_sterics,
    load_rotamer_library,
    validate_atomic_model,
)
from proteinlab.engine.atomic_packing import (
    AtomicPackingResult,
    InitialAtomicPackingUnavailable,
    pack_atomic,
)
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.geometry import BACKBONE_ATOMS, BackboneModel
from proteinlab.engine.structural_metrics import kabsch_ca
from proteinlab.engine.structure import validate_geometry, validate_model_integrity

SHORTLIST_SIZE = 4
MINIMUM_CA_RMSD_ANGSTROM = 1.0
PACKING_BUDGET = ExecutionBudget(max_evaluations=51, max_wall_ms=30000)


@cache
def _packing_library():
    return load_rotamer_library()


@lru_cache(maxsize=64)
def _fixed_pairs(sequence: str, *, include_terminal_oxygen: bool = False):
    sites = atomic_sites(sequence)
    names = {*BACKBONE_ATOMS, "CB"}
    if include_terminal_oxygen:
        names.add("OXT")
    fixed = np.array([site.name in names for site in sites])
    first, second = atomic_nonbonded_pairs(sequence)
    eligible = fixed[first] & fixed[second]
    first, second = first[eligible], second[eligible]
    radii = score_parameters()[0]["covalent_radii_angstrom"]
    limits = np.array(
        [
            radii[sites[i].element] + radii[sites[j].element]
            for i, j in zip(first, second, strict=True)
        ]
    )
    return first, second, limits


def _template_coordinates(backbone: BackboneModel) -> np.ndarray:
    return np.concatenate(
        [
            _place_site(backbone, i, _packing_library(), None)[0]
            for i in range(len(backbone.sequence))
        ]
    )


def immutable_intersection_count(backbone: BackboneModel) -> int:
    """Count clashes among N, Cα, C, O and Cβ, which χ moves cannot repair."""
    validate_model_integrity(backbone)
    if not validate_geometry(backbone).valid:
        raise ValueError("Fixed-atom screening requires a valid held backbone")
    first, second, limits = _fixed_pairs(backbone.sequence)
    # Use exactly the packer's placement instead of substituting the Cβ proxy.
    positions = _template_coordinates(backbone)
    distances = np.linalg.norm(positions[first] - positions[second], axis=1)
    return int(np.count_nonzero(distances < limits))


def diverse_packing_shortlist(
    ca, energies, calls, winner: int, *, slots: int = SHORTLIST_SIZE
) -> tuple[int, ...]:
    """Freeze a shortlist from archived coarse scores and proper Cα superposition."""
    if slots < 1:
        raise ValueError("A packable shortlist must retain the coarse winner")
    indices = [winner]
    for candidate in np.lexsort((calls, energies)):
        if len(indices) == slots:
            break
        if candidate != winner and all(
            (fit := kabsch_ca(ca[candidate], ca[index])) is not None
            and fit.rmsd_angstrom >= MINIMUM_CA_RMSD_ANGSTROM
            for index in indices
        ):
            indices.append(int(candidate))
    return tuple(indices)


@dataclass(frozen=True, slots=True)
class PackableSelection:
    index: int
    packing: AtomicPackingResult | None
    attempts: tuple[tuple[int, int], ...]
    immutable_rejects: tuple[tuple[int, int], ...]


def select_packable_backbone(
    shortlist: tuple[int, ...],
    energies: np.ndarray,
    calls: np.ndarray,
    build: Callable[[int], BackboneModel],
) -> PackableSelection:
    """Pack in coarse-score order and stop after the first hard-clear result.

    The shortlist starts with the coarse winner. If none clears, return that index
    with no atomic model. At most four backbones are sent to the packer, each with
    its own fixed budget. Skipped slots are never refilled outside the shortlist.
    """
    attempts = []
    rejected = []
    if not shortlist:
        raise ValueError("A packable shortlist requires the coarse winner")
    for index in sorted(shortlist, key=lambda index: (energies[index], calls[index])):
        if len(attempts) == SHORTLIST_SIZE:
            break
        backbone = build(index)
        fixed_intersections = immutable_intersection_count(backbone)
        if fixed_intersections:
            rejected.append((index, fixed_intersections))
            continue
        try:
            packing = pack_atomic(
                backbone, _packing_library(), budget=PACKING_BUDGET, residue_order="clash_priority"
            )
        except InitialAtomicPackingUnavailable as error:
            attempts.append((index, error.evaluations))
            continue
        attempts.append((index, packing.evaluations))
        if audit_atomic_sterics(
            backbone.sequence, packing.best_model.coordinates
        ).hard_steric_valid:
            validate_atomic_model(packing.best_model, _packing_library())
            return PackableSelection(index, packing, tuple(attempts), tuple(rejected))
    return PackableSelection(shortlist[0], None, tuple(attempts), tuple(rejected))
