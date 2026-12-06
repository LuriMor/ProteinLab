#!/usr/bin/env python3
"""Benchmark-only necessary packing-feasibility condition for the fixed Pro model.

No native/reference coordinates are used. Input must be an exact builder-valid
BackboneModel. A pass does not establish global packability or all-atom validity.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from proteinlab.engine.atomic import (
    COVALENT_SULFUR_ANGSTROM,
    ProlineClosureError,
    RotamerLibrary,
    _layout,
    _place_site,
    atomic_nonbonded_pairs,
    load_rotamer_library,
)
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.geometry import BackboneModel, Torsions, build_backbone

FIXED = frozenset(("N", "CA", "C", "O", "OXT"))
PRO_SIDECHAIN = frozenset(("CB", "CG", "CD"))


@dataclass(frozen=True)
class ProlinePuckerCheck:
    name: str
    closed: bool
    hard_intersections: int | None
    worst_penetration_angstrom: float | None


@dataclass(frozen=True)
class ProlineSiteCheck:
    residue_index: int
    feasible: bool
    puckers: tuple[ProlinePuckerCheck, ...]


@dataclass(frozen=True)
class ProlineFeasibility:
    feasible: bool
    sites: tuple[ProlineSiteCheck, ...]


@cache
def _library():
    return load_rotamer_library()


@cache
def _pairs(sequence):
    """Cache only topology and radii, never conformation-dependent decisions."""
    layout = _layout(sequence)
    first, second = atomic_nonbonded_pairs(sequence)
    fixed = np.array([a.name in FIXED for a in layout.atoms])
    radii, _ = score_parameters()
    radii = {**radii["covalent_radii_angstrom"], "S": COVALENT_SULFUR_ANGSTROM}
    per_atom = np.array([radii[a.element] for a in layout.atoms])
    result = {}
    for index, code in enumerate(sequence):
        if code != "P":
            continue
        pro = np.array([a.residue_index == index and a.name in PRO_SIDECHAIN for a in layout.atoms])
        forward = pro[first] & fixed[second]
        reverse = pro[second] & fixed[first]
        side = np.concatenate((first[forward], second[reverse]))
        partner = np.concatenate((second[forward], first[reverse]))
        limits = per_atom[side] + per_atom[partner]
        result[index] = (side - layout.spans[index].start, partner, limits)
    return layout, result


def check_proline_feasibility(
    backbone: BackboneModel, library: RotamerLibrary | None = None
) -> ProlineFeasibility:
    """Reject iff some Pro has no closed pucker clear of eligible fixed atoms.

    Exact only relative to existing discrete puckers, held backbone geometry and
    hard covalent-radius threshold. Ignores sidechain-sidechain collisions.
    """
    if "P" not in backbone.sequence:
        return ProlineFeasibility(True, ())
    library = _library() if library is None else library
    layout, pairs = _pairs(backbone.sequence)
    fixed = np.empty((len(layout.atoms), 3))
    for i, span in enumerate(layout.spans):
        fixed[span.start : span.start + 4] = backbone.coordinates[i]
    # The terminal OXT placement depends on fixed anchors only, not any rotamer.
    positions, _ = _place_site(backbone, len(backbone.sequence) - 1, library, None)
    fixed[-1] = positions[-1]
    sites = []
    for index, (side, partner, limits) in pairs.items():
        attempts = []
        for rotamer in library.candidates("P", backbone.torsions.omega[index]):
            try:
                positions, _ = _place_site(backbone, index, library, rotamer)
            except ProlineClosureError:
                attempts.append(ProlinePuckerCheck(rotamer.name, False, None, None))
                continue
            distances = np.linalg.norm(positions[side] - fixed[partner], axis=1)
            penetrations = limits - distances
            attempts.append(
                ProlinePuckerCheck(
                    rotamer.name,
                    True,
                    int(np.count_nonzero(penetrations > 0)),
                    float(max(0.0, penetrations.max(initial=0.0))),
                )
            )
        feasible = any(a.closed and a.hard_intersections == 0 for a in attempts)
        sites.append(ProlineSiteCheck(index, feasible, tuple(attempts)))
    return ProlineFeasibility(all(s.feasible for s in sites), tuple(sites))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument(
        "--protocol", type=Path, default=Path("codex/benchmarks/complete-pipeline-v1.json")
    )
    args = parser.parse_args()
    sequences = {
        c["id"]: c["sequence"] for c in json.loads(args.protocol.read_text())["constructs"]
    }
    rows = []
    for source in sorted(args.evidence.glob("*-exact-backbone.npz")):
        label = source.name.removesuffix("-exact-backbone.npz")
        data = np.load(source)
        torsions = Torsions(
            *(
                tuple(None if np.isnan(v) else float(v) for v in data[k])
                for k in ("phi", "psi", "omega")
            )
        )
        model = build_backbone(sequences[label.split("-")[0]], torsions)
        np.testing.assert_array_equal(model.coordinates, data["coordinates"])
        report = check_proline_feasibility(model)
        timings = []
        for _ in range(20):
            started = perf_counter()
            assert check_proline_feasibility(model) == report
            timings.append(perf_counter() - started)
        row = {"case": label, "report": asdict(report), "median_warm_seconds": median(timings)}
        rows.append(row)
        print(label, "feasible" if report.feasible else "infeasible", row["median_warm_seconds"])
    payload = {
        "cases": rows,
        "feasible": sum(r["report"]["feasible"] for r in rows),
        "infeasible": sum(not r["report"]["feasible"] for r in rows),
        "median_warm_seconds": median(r["median_warm_seconds"] for r in rows),
    }
    (args.evidence / "proline-feasibility.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
