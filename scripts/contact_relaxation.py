"""Opt-in candidate-local H-bond restrained torsion relaxation for research only.

No native/reference inputs. Optional isolated SciPy/MDTraj dependencies are shared
with the previous standalone bounded-relaxation diagnostic, not production.
"""

from dataclasses import dataclass
from math import isfinite, radians
from time import perf_counter

import numpy as np
from audit_projection_relaxation import TorsionRelaxation
from benchmark_secondary_structure import assign_dssp, beta_hbond_pairs
from scipy.optimize import minimize

from proteinlab.engine.energy import dssp_backbone_geometry, dssp_candidate_pairs
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.structure import GeometryReport, validate_geometry, validate_model_integrity

CONTACT_WEIGHT = 100.0


@dataclass(frozen=True, slots=True)
class SeedContact:
    acceptor_index: int
    donor_index: int
    oxygen_nitrogen_angstrom: float
    oxygen_hydrogen_angstrom: float
    dssp_energy_kcal_mol: float


def seed_contact_pairs(backbones, sequence):
    """Own-coordinate E-supported directional DSSP pairs, with |i-j|>=3.

    A single (residues,4,3) array returns one contact tuple. A batch returns a
    tuple of contact tuples. No label/reference/native pair can be supplied.
    """
    frames = np.asarray(backbones, dtype=np.float64)
    single = frames.ndim == 3
    if single:
        frames = frames[None]
    assignments = assign_dssp(frames, sequence)
    strands = beta_hbond_pairs(frames, sequence, assignments)
    donors, acceptors = dssp_candidate_pairs(sequence)
    data = score_data()
    output = []
    for coordinates, supported in zip(frames, strands, strict=True):
        geometry = dssp_backbone_geometry(
            coordinates, donors, acceptors, data=data, directional=True
        )
        contacts = []
        for d, a, on, oh, e in zip(
            geometry.donors,
            geometry.acceptors,
            geometry.oxygen_nitrogen,
            geometry.oxygen_hydrogen,
            geometry.energies,
            strict=True,
        ):
            if (int(a), int(d)) in supported and e < data.parameters["hbond_cutoff_kcal_per_mole"]:
                contacts.append(SeedContact(int(a), int(d), float(on), float(oh), float(e)))
        output.append(tuple(sorted(contacts, key=lambda c: (c.acceptor_index, c.donor_index))))
    return output[0] if single else tuple(output)


class FunctionCallLimit(RuntimeError):
    """Hard cap on actual objective/analytic-gradient evaluations."""


class ContactObjective(TorsionRelaxation):
    """Frozen base objective plus normalized own-seed O-N distance preservation."""

    def __init__(self, start, evaluator, seed_pairs, contact_weight, max_calls):
        super().__init__(start, evaluator)
        self.seed_pairs = tuple(seed_pairs)
        self.contact_weight = contact_weight
        self.max_calls = max_calls
        self.initial_value = None
        self.latest_model = start

    def build(self, delta):
        model = super().build(delta)
        self.latest_model = model
        return model

    def evaluate(self, delta, *, gradient=True):
        if self.calls >= self.max_calls:
            raise FunctionCallLimit("Research objective function-call cap reached")
        # Reuse the exact frozen base value/Jacobian, correcting only bookkeeping
        # after its call so final selection uses the complete restrained objective.
        previous_best, previous_delta = self.best_value, self.best_delta
        base = super().evaluate(delta, gradient=gradient)
        self.best_value, self.best_delta = previous_best, previous_delta
        value, derivative = base if gradient else (base, None)
        penalty = 0.0
        if self.contact_weight and self.seed_pairs:
            xyz = self.latest_model.coordinates.reshape(-1, 3)
            first = np.array([4 * c.acceptor_index + 3 for c in self.seed_pairs])
            second = np.array([4 * c.donor_index for c in self.seed_pairs])
            initial = np.array([c.oxygen_nitrogen_angstrom for c in self.seed_pairs])
            vectors = xyz[first] - xyz[second]
            distances = np.linalg.norm(vectors, axis=1)
            difference = distances - initial
            normalization = self.contact_weight / len(self.seed_pairs)
            penalty = normalization * float(np.sum((difference / initial) ** 2))
            if gradient:
                cartesian = np.zeros_like(xyz)
                pair_gradient = (
                    2 * normalization * difference / (initial**2 * np.maximum(distances, 1e-8))
                )[:, None] * vectors
                np.add.at(cartesian, first, pair_gradient)
                np.add.at(cartesian, second, -pair_gradient)
                forces = np.cumsum(cartesian[::-1], axis=0)[::-1]
                torques = np.cumsum(np.cross(xyz, cartesian)[::-1], axis=0)[::-1]
                extra = []
                for kind, i in self.axes:
                    n, ca, c, _ = self.latest_model.coordinates[i]
                    origin, axis, cut = (
                        (ca, ca - n, 4 * i + 2) if kind == "phi" else (c, c - ca, 4 * i + 3)
                    )
                    axis = axis / np.linalg.norm(axis)
                    extra.append(float(np.dot(axis, torques[cut] - np.cross(origin, forces[cut]))))
                derivative = derivative + np.array(extra)
        value += penalty
        if self.initial_value is None:
            self.initial_value = value
        if value < self.best_value:
            self.best_value = value
            self.best_delta = np.array(delta, copy=True)
        if self.trace and self.trace[-1]["call"] == self.calls:
            self.trace[-1]["objective"] = value
            self.trace[-1]["contact_penalty"] = penalty
            self.trace[-1]["seed_pairs"] = len(self.seed_pairs)
        return (value, derivative) if gradient else value


@dataclass(frozen=True, slots=True)
class ContactRelaxationResult:
    initial_model: BackboneModel
    best_model: BackboneModel
    initial_objective: float
    best_objective: float
    evaluations: int
    termination: str
    seed_pairs: tuple[SeedContact, ...]
    retained_pairs: tuple[SeedContact, ...]
    final_detected_pairs: tuple[SeedContact, ...]
    initial_geometry: GeometryReport
    final_geometry: GeometryReport
    elapsed_seconds: float
    max_torsion_delta_degrees: float
    delta_radians: tuple[float, ...]
    trace: tuple[dict, ...]
    optimizer_success: bool
    optimizer_message: str
    contact_weight: float


def relax_contacts(
    start_model,
    *,
    contact_weight=CONTACT_WEIGHT,
    max_calls=63,
    max_wall_seconds=5.0,
    bound_degrees=5.0,
):
    """Compare weight0/100 at equal caps; never rescore with stock/native metrics.

    Input is one exact default fixed-geometry BackboneModel. Result selection is
    exclusively the best evaluated restrained objective. Final retained contacts
    must still satisfy the full own-coordinate strand/directional detector.
    """
    if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
        raise ValueError("max_calls must be a positive integer")
    if not isfinite(contact_weight) or contact_weight < 0:
        raise ValueError("Contact weight must be finite and nonnegative")
    if not isfinite(max_wall_seconds) or max_wall_seconds <= 0:
        raise ValueError("Research wall cap must be finite and positive")
    if not isfinite(bound_degrees) or not 0 < bound_degrees <= 15:
        raise ValueError("Research torsion bound must be positive and at most15degrees")
    started = perf_counter()
    validate_model_integrity(start_model)
    if start_model.geometry_library is not None:
        raise ValueError("Contact relaxation requires unchanged default fixed geometry")
    before = validate_geometry(start_model)
    if not before.valid:
        raise ValueError("Invalid initial fixed backbone geometry")
    # This constructor prepares only standard score pairs/parameters; its full
    # composite evaluator is never called by the relaxation or final selection.
    from proteinlab.engine.energy import MolecularEvaluator

    seeds = seed_contact_pairs(start_model.coordinates, start_model.sequence)
    objective = ContactObjective(
        start_model, MolecularEvaluator(start_model.sequence), seeds, contact_weight, max_calls
    )
    objective.deadline = started + max_wall_seconds
    zero = np.zeros(len(objective.axes))
    success = False
    message = ""
    termination = "optimizer_finished"
    if not len(zero):
        objective.evaluate(zero)
        termination = "no_active_torsions"
        success = True
    else:
        try:
            result = minimize(
                objective.evaluate,
                zero,
                jac=True,
                method="L-BFGS-B",
                bounds=[(-radians(bound_degrees), radians(bound_degrees))] * len(zero),
                options={
                    "maxiter": 500,
                    "maxfun": max_calls,
                    "gtol": 1e-6,
                    "ftol": 1e-11,
                    "maxls": 30,
                },
            )
            success = bool(result.success)
            message = str(result.message)
            if not success:
                termination = "optimizer_stopped"
        except FunctionCallLimit as error:
            termination = "function_call_cap"
            message = str(error)
        except TimeoutError as error:
            termination = "wall_cap"
            message = str(error)
    if objective.initial_value is None:
        # Setup exhausted the wall cap before any scored trial; preserve input
        # without inventing a zero objective or an evaluated result.
        raise TimeoutError("Research setup exhausted its wall cap before initial evaluation")
    after = objective.build(objective.best_delta)
    validate_model_integrity(after)
    final = validate_geometry(after)
    if not final.valid:
        raise ValueError("Relaxation changed fixed covalent geometry")
    if after.torsions.omega != start_model.torsions.omega:
        raise ValueError("Held omega changed")
    if any(
        after.torsions.phi[i] != start_model.torsions.phi[i]
        for i, c in enumerate(start_model.sequence)
        if c == "P"
    ):
        raise ValueError("Held Pro phi changed")
    detected = seed_contact_pairs(after.coordinates, after.sequence)
    ids = {(c.acceptor_index, c.donor_index) for c in seeds}
    retained = tuple(c for c in detected if (c.acceptor_index, c.donor_index) in ids)
    max_delta = float(np.degrees(np.max(np.abs(objective.best_delta), initial=0)))
    if max_delta > bound_degrees + 1e-8:
        raise ValueError("Research torsion bound violated")
    return ContactRelaxationResult(
        start_model,
        after,
        float(objective.initial_value),
        objective.best_value,
        objective.calls,
        termination,
        seeds,
        retained,
        detected,
        before,
        final,
        perf_counter() - started,
        max_delta,
        tuple(map(float, objective.best_delta)),
        tuple(objective.trace),
        success,
        message,
        contact_weight,
    )
