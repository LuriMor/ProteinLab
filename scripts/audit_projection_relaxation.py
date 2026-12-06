#!/usr/bin/env python3
"""Bounded native-start diagnostic: torsion-only clash repair without reference objective.

Optional isolated SciPy/MDTraj dependencies; does not modify the production engine.
"""

import argparse
import json
import platform
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from math import log1p, radians
from pathlib import Path
from time import perf_counter

import mdtraj
import numpy as np
import scipy
from audit_folding_score import experimental_backbones, project_native, steric_diagnostics
from benchmark_secondary_structure import assign_dssp
from scipy.optimize import minimize

from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.geometry import BACKBONE_ATOMS, build_backbone
from proteinlab.engine.structural_metrics import kabsch_ca
from proteinlab.engine.structure import export_mmcif, validate_geometry, validate_model_integrity

ROOT = Path(__file__).resolve().parents[1]
BOUNDS_DEGREES = (5.0, 15.0)
HARD_MARGIN = 0.05
HARD_WEIGHT = 100.0
TORSION_WEIGHT = 10.0
MAX_ITERATIONS = 500
MAX_FUNCTIONS = 2000
MAX_WALL_SECONDS = 30.0


class TorsionRelaxation:
    """Objective contains candidate distances and initial torsions only."""

    def __init__(self, start, evaluator):
        self.start = start
        self.axes = [("phi", i) for i, c in enumerate(start.sequence) if i and c != "P"]
        self.axes += [("psi", i) for i in range(len(start.sequence) - 1)]
        self.first, self.second = evaluator._steric_i, evaluator._steric_j
        self.diameters, self.hard = evaluator._steric_min, evaluator._hard_min
        self.deadline = None
        self.calls = 0
        self.best_value = float("inf")
        self.best_delta = np.zeros(len(self.axes))
        self.trace = []

    def build(self, delta):
        phi, psi = list(self.start.torsions.phi), list(self.start.torsions.psi)
        for (kind, i), change in zip(self.axes, delta, strict=True):
            vector = phi if kind == "phi" else psi
            vector[i] += float(change)
        return build_backbone(
            self.start.sequence, replace(self.start.torsions, phi=tuple(phi), psi=tuple(psi))
        )

    def evaluate(self, delta, *, gradient=True):
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise TimeoutError("Predeclared relaxation wall cap reached")
        model = self.build(delta)
        xyz = model.coordinates.reshape(-1, 3)
        separation = xyz[self.first] - xyz[self.second]
        distances = np.linalg.norm(separation, axis=1)
        safe = np.maximum(distances, 1e-8)
        contact = distances < self.diameters
        ratio = np.zeros_like(safe)
        ratio[contact] = (self.diameters[contact] / safe[contact]) ** 6
        wca_terms = (ratio - 1) ** 2 * contact
        wca = float(wca_terms.sum())
        penetration = np.maximum(self.hard + HARD_MARGIN - distances, 0)
        hard_cost = float(np.dot(penetration, penetration))
        regularization = float(np.dot(delta, delta))
        value = log1p(wca) + HARD_WEIGHT * hard_cost + TORSION_WEIGHT * regularization
        self.calls += 1
        if value < self.best_value:
            self.best_value = value
            self.best_delta = np.array(delta, copy=True)
        if self.calls == 1 or self.calls % 20 == 0:
            self.trace.append(
                {
                    "call": self.calls,
                    "objective": value,
                    "wca": wca,
                    "hard_intersections": int(np.count_nonzero(distances < self.hard)),
                    "max_torsion_delta_degrees": float(
                        np.degrees(np.max(np.abs(delta), initial=0))
                    ),
                }
            )
        if not gradient:
            return value
        # dWCA/dd = 12*(r6-r12)/d; differentiate log1p(total WCA).
        slope = 12 * (ratio - ratio**2) / safe / (1 + wca)
        slope -= 2 * HARD_WEIGHT * penetration
        pair_gradient = (slope / safe)[:, None] * separation
        cartesian = np.zeros_like(xyz)
        np.add.at(cartesian, self.first, pair_gradient)
        np.add.at(cartesian, self.second, -pair_gradient)
        # Every defined torsion rigidly rotates a contiguous downstream atom suffix.
        # Suffix torques project the Cartesian gradient without an O(axes*atoms) tensor.
        suffix_force = np.cumsum(cartesian[::-1], axis=0)[::-1]
        suffix_torque = np.cumsum(np.cross(xyz, cartesian)[::-1], axis=0)[::-1]
        result = []
        for kind, i in self.axes:
            n, ca, c, _ = model.coordinates[i]
            origin, axis, cut = (ca, ca - n, 4 * i + 2) if kind == "phi" else (c, c - ca, 4 * i + 3)
            axis = axis / np.linalg.norm(axis)
            result.append(
                float(np.dot(axis, suffix_torque[cut] - np.cross(origin, suffix_force[cut])))
            )
        return value, np.array(result) + 2 * TORSION_WEIGHT * delta


def gradient_gate(objective):
    # All variables and two different states, not just a favorable selected component.
    checks = []
    eps = 1e-6
    for probe in (
        np.zeros(len(objective.axes)),
        np.sin(np.arange(len(objective.axes))) * radians(0.2),
    ):
        _, analytic = objective.evaluate(probe)
        numerical = []
        for i in range(len(probe)):
            step = np.zeros_like(probe)
            step[i] = eps
            numerical.append(
                (
                    objective.evaluate(probe + step, gradient=False)
                    - objective.evaluate(probe - step, gradient=False)
                )
                / (2 * eps)
            )
        numerical = np.array(numerical)
        error = float(np.max(np.abs(analytic - numerical), initial=0))
        relative = error / max(float(np.max(np.abs(numerical), initial=0)), 1.0)
        checks.append({"max_gradient_absolute_error": error, "max_gradient_scaled_error": relative})
        if relative > 2e-5:
            raise ValueError(f"Analytic torsion gradient failed central gate: {checks[-1]}")
    return checks


def independent_hard_count(model, evaluator):
    # Separately build the covalent graph and traverse three hops, not its path-index shortcut.
    count = len(model.sequence) * 4
    graph = [set() for _ in range(count)]
    for i in range(len(model.sequence)):
        for a, b in ((4 * i, 4 * i + 1), (4 * i + 1, 4 * i + 2), (4 * i + 2, 4 * i + 3)):
            graph[a].add(b)
            graph[b].add(a)
        if i:
            graph[4 * i - 2].add(4 * i)
            graph[4 * i].add(4 * i - 2)
    expected = set()
    for i in range(count):
        seen = {i}
        frontier = {i}
        for _ in range(3):
            frontier = {j for k in frontier for j in graph[k]} - seen
            seen.update(frontier)
        expected.update((i, j) for j in range(i + 1, count) if j not in seen)
    actual = set(zip(evaluator._steric_i.tolist(), evaluator._steric_j.tolist(), strict=True))
    if actual != expected:
        raise ValueError("Independent backbone pair-graph mismatch")
    radii = {"N": 0.71, "CA": 0.76, "C": 0.76, "O": 0.66}
    xyz = model.coordinates.reshape(-1, 3)
    clashes = []
    for i, j in sorted(expected):
        distance = float(np.linalg.norm(xyz[i] - xyz[j]))
        limit = radii[BACKBONE_ATOMS[i % 4]] + radii[BACKBONE_ATOMS[j % 4]]
        if distance < limit:
            clashes.append(
                {
                    "first": [i // 4, BACKBONE_ATOMS[i % 4]],
                    "second": [j // 4, BACKBONE_ATOMS[j % 4]],
                    "distance_angstrom": distance,
                    "limit_angstrom": limit,
                }
            )
    return clashes


def ca_rmsd(model, reference):
    fit = kabsch_ca(model.coordinates[:, 1], reference[:, 1])
    if fit is None:
        raise ValueError("Undefined proper C-alpha superposition")
    return fit.rmsd_angstrom


def evaluate_only(model, start, experimental, evaluator):
    validate_model_integrity(model)
    geometry = validate_geometry(model)
    if not geometry.valid:
        raise ValueError("Relaxation violated fixed covalent geometry")
    steric = steric_diagnostics(evaluator, model.coordinates)
    independent = independent_hard_count(model, evaluator)
    if len(independent) != steric["hard_backbone_overlaps"]:
        raise ValueError("Hard-count oracle disagreement")
    assignments = assign_dssp(
        np.array([experimental, start.coordinates, model.coordinates]), model.sequence
    )
    labels = ["".join(frame) for frame in assignments]
    return {
        "steric": steric,
        "independent_hard_pairs": independent,
        "ca_rmsd_to_projected_start_angstrom": ca_rmsd(model, start.coordinates),
        "ca_rmsd_to_experimental_angstrom": ca_rmsd(model, experimental),
        "dssp": labels[2],
        "experimental_dssp": labels[0],
        "projected_start_dssp": labels[1],
        "dssp_counts": dict(Counter(labels[2])),
        "dssp_agreement_to_experimental": float(np.mean(assignments[2] == assignments[0])),
        "geometry": asdict(geometry),
        "coordinate_sha256": sha256(model.coordinates.tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--references",
        type=Path,
        default=ROOT / ".local/evidence/scientific-folding/panel-heldout-v1-raw",
    )
    parser.add_argument("--targets", nargs="+", default=["7UWY", "8SHM", "2KI0", "8SKX"])
    args = parser.parse_args()
    allowed = {"7UWY", "8SHM", "2KI0", "8SKX"}
    if set(args.targets) - allowed:
        parser.error("Only the four declared diagnostic constructs are permitted")
    protocol_path = ROOT / "codex/benchmarks/panel-heldout-v1.json"
    protocol = json.loads(protocol_path.read_text())
    reference_path = args.references / "references.json"
    references = json.loads(reference_path.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment": "bounded-fixed-geometry-native-start-diagnostic-v1",
        "targets": args.targets,
        "model_policy": "First deposited model, exact frozen ordered chain/range",
        "objective": "log1p(sumWCA)+100*sum(max(hard_limit+0.05A-distance,0)^2)+10*sum(delta_radians^2)",
        "coordinate_policy": "Production project_native; fixed sourced bonds/angles, planar incoming omega, Pro phi held",
        "bounds_degrees": BOUNDS_DEGREES,
        "max_iterations": MAX_ITERATIONS,
        "max_functions": MAX_FUNCTIONS,
        "max_wall_seconds": MAX_WALL_SECONDS,
        "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "references_sha256": sha256(reference_path.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mdtraj": mdtraj.__version__,
        "python": platform.python_version(),
        "selection": "Best evaluated objective only, no reference coordinates after initial diagnostic projection",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    with (args.output / "rows.jsonl").open("x", buffering=1) as stream:
        for target in args.targets:
            construct = next(c for c in protocol["constructs"] if c["id"] == target)
            source = next(r for r in references if r["construct"] == target)["experimental"]
            native = next(experimental_backbones(args.references, construct, source))
            start = project_native(construct["sequence"], native)
            evaluator = MolecularEvaluator(start.sequence)
            before = evaluate_only(start, start, native, evaluator)
            (args.output / f"{target}-projected-start.mmcif").write_text(export_mmcif(start))
            gate_objective = TorsionRelaxation(start, evaluator)
            gate_started = perf_counter()
            gate = gradient_gate(gate_objective)
            gate_seconds = perf_counter() - gate_started
            for bound in BOUNDS_DEGREES:
                row = {
                    "target": target,
                    "bound_degrees": bound,
                    "before": before,
                    "gradient_gate": gate,
                    "gradient_gate_seconds": gate_seconds,
                }
                objective = TorsionRelaxation(start, evaluator)
                zero = np.zeros(len(objective.axes))
                objective.deadline = perf_counter() + MAX_WALL_SECONDS
                started = perf_counter()
                try:
                    result = minimize(
                        objective.evaluate,
                        zero,
                        jac=True,
                        method="L-BFGS-B",
                        bounds=[(-radians(bound), radians(bound))] * len(zero),
                        options={
                            "maxiter": MAX_ITERATIONS,
                            "maxfun": MAX_FUNCTIONS,
                            "gtol": 1e-6,
                            "ftol": 1e-11,
                            "maxls": 30,
                        },
                    )
                    row.update(
                        optimizer_success=bool(result.success),
                        optimizer_message=str(result.message),
                        iterations=int(result.nit),
                    )
                    row["status"] = "completed"
                except (TimeoutError, ValueError, FloatingPointError, OverflowError) as error:
                    row.update(status="stopped", error_type=type(error).__name__, error=str(error))
                row.update(
                    wall_seconds=perf_counter() - started,
                    objective_calls=objective.calls,
                    trace=objective.trace,
                    best_relaxation_objective=objective.best_value,
                )
                after = objective.build(objective.best_delta)
                if after.torsions.omega != start.torsions.omega:
                    raise ValueError("Held omega changed")
                if any(
                    after.torsions.phi[i] != start.torsions.phi[i]
                    for i, c in enumerate(start.sequence)
                    if c == "P"
                ):
                    raise ValueError("Held Pro phi changed")
                row["after"] = evaluate_only(after, start, native, evaluator)
                row["torsion_delta_degrees"] = np.degrees(objective.best_delta).tolist()
                row["max_torsion_delta_degrees"] = float(
                    np.max(np.abs(row["torsion_delta_degrees"]), initial=0)
                )
                if row["max_torsion_delta_degrees"] > bound + 1e-8:
                    raise ValueError("Bound violation")
                (args.output / f"{target}-bound{bound:g}-after.mmcif").write_text(
                    export_mmcif(after, optimized=True)
                )
                np.savez(
                    args.output / f"{target}-bound{bound:g}-exact.npz",
                    experimental=native,
                    projected_start=start.coordinates,
                    relaxed=after.coordinates,
                    delta_radians=objective.best_delta,
                    phi=np.array(after.torsions.phi, dtype=float),
                    psi=np.array(after.torsions.psi, dtype=float),
                    omega=np.array(after.torsions.omega, dtype=float),
                )
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    target,
                    bound,
                    row["status"],
                    before["steric"]["hard_backbone_overlaps"],
                    "->",
                    row["after"]["steric"]["hard_backbone_overlaps"],
                    "WCA",
                    before["steric"]["wca_sum"],
                    "->",
                    row["after"]["steric"]["wca_sum"],
                    "RMSDstart",
                    row["after"]["ca_rmsd_to_projected_start_angstrom"],
                    "calls",
                    objective.calls,
                    "seconds",
                    row["wall_seconds"],
                    flush=True,
                )
    summary = [
        {
            "target": r["target"],
            "bound_degrees": r["bound_degrees"],
            "status": r["status"],
            "optimizer_success": r.get("optimizer_success"),
            "before_hard": r["before"]["steric"]["hard_backbone_overlaps"],
            "after_hard": r["after"]["steric"]["hard_backbone_overlaps"],
            "before_wca": r["before"]["steric"]["wca_sum"],
            "after_wca": r["after"]["steric"]["wca_sum"],
            "rmsd_to_start": r["after"]["ca_rmsd_to_projected_start_angstrom"],
            "before_rmsd_to_experimental": r["before"]["ca_rmsd_to_experimental_angstrom"],
            "after_rmsd_to_experimental": r["after"]["ca_rmsd_to_experimental_angstrom"],
            "wall_seconds": r["wall_seconds"],
            "objective_calls": r["objective_calls"],
        }
        for r in rows
    ]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
