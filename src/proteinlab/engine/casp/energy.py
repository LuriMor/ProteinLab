"""Exact batched scoring of the coarse trans-backbone search representation."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite, pi
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.casp.steric import StericTopology, sparse_steric
from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.energy import SCORE_UNITS, electrostatic_constants
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.ramachandran import category_for

if TYPE_CHECKING:
    from proteinlab.engine.casp.cuda_distances import CudaIndexedDistances
    from proteinlab.engine.casp.cuda_hbond import CudaHbondPairs

TERMS = ("steric", "mj", "electrostatic", "torsion", "hbond", "restraint")
RAW_UNITS = dict.fromkeys(TERMS, SCORE_UNITS)
# Limit live candidate/pair intermediates independently of total batch size.
BATCH_CHUNK = 64
PAIR_CHUNK = 8192
# Conservative crossover from matched synthetic and seeded-search CPU runs.
SPARSE_STERIC_MIN_RESIDUES = 46

Device = Literal["auto", "cpu", "cuda"]
StericKernel = Literal["auto", "dense", "sparse"]
FloatArray = NDArray[np.float64]


def _cpu_cartesian_distance(deltas: Iterator[FloatArray]) -> FloatArray:
    """Reduce fresh FP64 x/y/z deltas in the same order as the dense three-vector sum."""
    squared = next(deltas)
    np.square(squared, out=squared)
    for delta in deltas:
        np.square(delta, out=delta)
        np.add(squared, delta, out=squared)
    return np.sqrt(squared, out=squared)


@dataclass(frozen=True, slots=True)
class DistanceRestraint:
    """A Cα distance observation with a standard deviation, both in ångströms."""

    i: int
    j: int
    target_angstrom: float
    sigma_angstrom: float


def _array_backend(device: Device):
    if device == "cpu":
        return np
    if device not in ("auto", "cuda"):
        raise ValueError(f"Unknown CASP scoring device {device!r}")
    try:
        import cupy
    except (ImportError, OSError) as error:
        if device == "cuda":
            raise RuntimeError("CASP CUDA scoring requires the optional CuPy runtime") from error
        return np
    try:
        # Include a kernel, since a visible device alone does not prove NVRTC works.
        if cupy.cuda.runtime.getDeviceCount() > 0:
            (cupy.zeros(1, dtype=cupy.float64) + 1).get()
            return cupy
    except (
        cupy.cuda.runtime.CUDARuntimeError,
        cupy.cuda.compiler.CompileException,
        OSError,
        RuntimeError,
    ) as error:
        if device == "cuda":
            raise RuntimeError("CASP CUDA scoring could not initialize CuPy") from error
    if device == "cuda":
        raise RuntimeError("CASP CUDA scoring requires an accessible NVIDIA GPU")
    return np


class BatchEnergy:
    """Sum fixed-topology pair, torsion and optional Gaussian restraint terms.

    Every column is dimensionless in the existing reduced-score convention.
    Inputs use N/Cα/C/O coordinates and fitted side-chain centers in ångströms.
    Glycine uses Cα for its center. Torsions are φ/ψ with fixed trans ω and the
    terminal φ/ψ rows omitted from the conformational prior.
    CPU batches of at least 46 residues use the exact sparse steric kernel by
    default. Smaller CPU batches and CUDA use the dense steric kernel.
    """

    def __init__(
        self,
        sequence: str,
        device: Device = "auto",
        *,
        steric: StericKernel = "auto",
        fuse_cuda_distances: bool = False,
        fuse_cuda_hbond: bool = False,
    ) -> None:
        self.sequence = normalize_sequence(sequence)
        self._xp = xp = _array_backend(device)
        self.device = "cpu" if xp is np else "cuda"
        if steric not in ("auto", "dense", "sparse"):
            raise ValueError(f"Unknown CASP steric kernel {steric!r}")
        if steric == "sparse" and xp is not np:
            raise ValueError("The sparse CASP steric kernel requires CPU scoring")
        data = score_data()
        self.dataset_versions = data.dataset_versions.copy()
        self._parameters = p = data.parameters
        self._electrostatics = electrostatic_constants(data)
        count = len(self.sequence)

        if steric == "auto":
            steric = "sparse" if xp is np and count >= SPARSE_STERIC_MIN_RESIDUES else "dense"
        topology = StericTopology.from_parameters(p, count)
        self.steric_kernel = steric
        self._steric_topology = topology if steric == "sparse" else None
        self._steric = (
            None
            if self._steric_topology is not None
            else tuple(xp.asarray(a) for a in topology.dense_arrays())
        )

        i, j = np.triu_indices(count, p["mj_minimum_sequence_separation"])
        letters = np.array([data.mj_order.index(letter) for letter in self.sequence])
        self._contact = tuple(xp.asarray(a) for a in (i, j, data.mj_rt[letters[i], letters[j]]))
        self._glycine = xp.asarray(
            [i for i, code in enumerate(self.sequence) if code == "G"], dtype=np.intp
        )

        charged = [i for i, code in enumerate(self.sequence) if code in p["sidechain_charges"]]
        self._charged = xp.asarray(charged, dtype=np.intp)
        sites = np.array([0, count - 1, *charged])
        charge = np.array(
            [
                p["terminal_charges"]["n_terminus"],
                p["terminal_charges"]["c_terminus"],
                *(p["sidechain_charges"][self.sequence[i]] for i in charged),
            ]
        )
        i, j = np.triu_indices(len(sites), 1)
        separated = abs(sites[i] - sites[j]) >= 2
        i, j = i[separated], j[separated]
        self._charge = tuple(xp.asarray(a) for a in (i, j, charge[i] * charge[j]))

        self._donors = np.array(
            [i for i, code in enumerate(self.sequence) if i and code != "P"], dtype=np.intp
        )
        categories = tuple(data.rama_probabilities)
        tables = np.stack([data.rama_probabilities[category] for category in categories])
        self._rama = xp.asarray(tables)
        self._rama_peak = xp.asarray(tables.max(axis=(1, 2)))
        self._rama_categories = xp.asarray(
            [
                categories.index(category_for(self.sequence, i, pi).value)
                for i in range(1, count - 1)
            ],
            dtype=np.intp,
        )
        self._pool = None if xp is np else xp.cuda.MemoryPool()
        self.peak_vram_bytes: int | None = None if xp is np else 0
        self._cuda_distances: CudaIndexedDistances | None = None
        self._cuda_distance_status = "disabled"
        self._fused_distance_calls = self._dense_distance_calls = 0
        if fuse_cuda_distances:
            from proteinlab.engine.casp.cuda_distances import create_cuda_indexed_distances

            self._cuda_distances, self._cuda_distance_status = create_cuda_indexed_distances(xp)
        self._cuda_hbond: CudaHbondPairs | None = None
        self._cuda_hbond_status = "disabled"
        self._fused_hbond_chunks = self._dense_hbond_chunks = 0
        if fuse_cuda_hbond:
            from proteinlab.engine.casp.cuda_hbond import create_cuda_hbond_pairs

            self._cuda_hbond, self._cuda_hbond_status = create_cuda_hbond_pairs(
                xp, self._parameters, self._hbond_pairs
            )

    @property
    def cuda_indexed_distance_provenance(self) -> dict[str, str | int | None]:
        kernel = self._cuda_distances
        return {
            "status": kernel.status if kernel is not None else self._cuda_distance_status,
            "order": kernel.order if kernel is not None else None,
            "fused_calls": self._fused_distance_calls,
            "dense_calls": self._dense_distance_calls,
        }

    @property
    def cuda_hbond_provenance(self) -> dict[str, str | int | None]:
        kernel = self._cuda_hbond
        return {
            "status": kernel.status if kernel is not None else self._cuda_hbond_status,
            "order": "xzy" if kernel is not None else None,
            "fused_chunks": self._fused_hbond_chunks,
            "dense_chunks": self._dense_hbond_chunks,
        }

    def _pair_distances(self, xyz, i, j):
        if self._xp is np:
            # Component gathers preserve the pair-major strides of the dense distance array.
            return _cpu_cartesian_distance(xyz[:, i, dim] - xyz[:, j, dim] for dim in range(3))
        if self._cuda_distances is not None:
            distances = self._cuda_distances(xyz, i, j)
            if distances is not None:
                self._fused_distance_calls += 1
                return distances
        if self._cuda_distance_status != "disabled":
            self._dense_distance_calls += 1
        delta = xyz[:, i] - xyz[:, j]
        return self._xp.sqrt((delta * delta).sum(axis=-1))

    def _steric_score(self, xyz):
        if self._steric_topology is not None:
            return sparse_steric(xyz, self._steric_topology, PAIR_CHUNK)
        xp = self._xp
        i, j, vdw, hard = self._steric
        total = xp.zeros(len(xyz), dtype=xp.float64)
        for start in range(0, len(i), PAIR_CHUNK):
            block = slice(start, start + PAIR_CHUNK)
            r = self._pair_distances(xyz, i[block], j[block])
            # Clamp rejected distances only to keep invalid rows finite until the gate.
            bump = xp.maximum((vdw[block] / xp.maximum(r, hard[block])) ** 6 - 1, 0)
            total += (bump * bump).sum(axis=1)
            total = xp.where((r < hard[block]).any(axis=1), xp.inf, total)
        return total

    def _contact_score(self, xyz):
        xp = self._xp
        i, j, potential = self._contact
        total = xp.zeros(len(xyz), dtype=xp.float64)
        for start in range(0, len(i), PAIR_CHUNK):
            block = slice(start, start + PAIR_CHUNK)
            r = self._pair_distances(xyz, i[block], j[block])
            total += ((r <= self._parameters["mj_cutoff_angstrom"]) * potential[block]).sum(axis=1)
            total = xp.where((r <= 0).any(axis=1), xp.inf, total)
        return total

    def _electrostatic_score(self, coordinates, centers):
        xp = self._xp
        i, j, product = self._charge
        sites = xp.concatenate(
            (coordinates[:, :1, 0], coordinates[:, -1:, 3], centers[:, self._charged]), axis=1
        )
        constants = self._electrostatics
        total = xp.zeros(len(sites), dtype=xp.float64)
        for start in range(0, len(i), PAIR_CHUNK):
            block = slice(start, start + PAIR_CHUNK)
            r = self._pair_distances(sites, i[block], j[block])
            positive = r > 0
            safe_r = xp.where(positive, r, 1)
            interaction = (
                product[block] * xp.exp(-safe_r / constants.debye_length_angstrom) / safe_r
            )
            total += interaction.sum(axis=1)
            total = xp.where(positive.all(axis=1), total, xp.inf)
        return total * (constants.coulomb_kcal_angstrom_per_mole / constants.rt_kcal_per_mole)

    def _torsion_score(self, angles):
        xp = self._xp
        size = self._rama.shape[-1]
        finite = xp.isfinite(angles)
        # Index the table safely when an interior angle is invalid.
        angles = xp.where(finite, angles, 0)
        positions = xp.remainder((angles + pi) * size / (2 * pi) - 0.5, size)
        grid = positions.astype(np.intp)
        # Floating remainder can round a tiny negative input up to size.
        i, j = grid[:, :, 0] % size, grid[:, :, 1] % size
        dx, dy = (positions - grid).transpose(2, 0, 1)
        category = self._rama_categories
        p = (
            (1 - dx) * (1 - dy) * self._rama[category, i, j]
            + dx * (1 - dy) * self._rama[category, (i + 1) % size, j]
            + (1 - dx) * dy * self._rama[category, i, (j + 1) % size]
            + dx * dy * self._rama[category, (i + 1) % size, (j + 1) % size]
        )
        return xp.where(
            finite.all(axis=(1, 2)), -xp.log(p / self._rama_peak[category]).sum(axis=1), xp.inf
        )

    def _hbond_pairs(self, oxygen, carbon, nitrogen, hydrogen, coupling):
        xp = self._xp
        p = self._parameters
        distances = tuple(
            xp.linalg.norm(a - b, axis=-1)
            for a, b in (
                (oxygen, nitrogen),
                (carbon, hydrogen),
                (oxygen, hydrogen),
                (carbon, nitrogen),
            )
        )
        singular = (
            (distances[0] <= 0) | (distances[1] <= 0) | (distances[2] <= 0) | (distances[3] <= 0)
        )
        a, b, c, d = (xp.where(r > 0, r, 1) for r in distances)
        values = xp.maximum(
            coupling * (1 / a + 1 / b - 1 / c - 1 / d), p["hbond_floor_kcal_per_mole"]
        )
        return values, singular

    def _hbond_score(self, coordinates):
        xp = self._xp
        p = self._parameters
        count = len(self.sequence)
        acceptors = xp.arange(count) if self._cuda_hbond is None else None
        donor_chunk = max(1, PAIR_CHUNK // count)
        total = xp.zeros(len(coordinates), dtype=xp.float64)
        limit = min(p["hbond_acceptors_per_donor"], count)
        coupling = (
            p["hbond_coulomb_kcal_angstrom_per_mole"]
            * p["hbond_carbonyl_charge_e"]
            * p["hbond_donor_charge_e"]
        )
        ca, carbon, oxygen = (coordinates[:, None, :, i] for i in (1, 2, 3))
        for start in range(0, len(self._donors), donor_chunk):
            donors = xp.asarray(self._donors[start : start + donor_chunk])
            nitrogen = coordinates[:, :, 0][:, donors, None]
            direction = (coordinates[:, :, 2] - coordinates[:, :, 3])[:, donors - 1, None]
            norm = xp.linalg.norm(direction, axis=-1, keepdims=True)
            hydrogen = nitrogen + direction * (
                p["hbond_virtual_nh_angstrom"] / xp.where(norm > 0, norm, 1)
            )
            if xp is np:
                donor_ca = coordinates[:, :, 1][:, donors, None]
                eligible = (abs(donors[:, None] - acceptors) >= 2) & (
                    _cpu_cartesian_distance(donor_ca[..., dim] - ca[..., dim] for dim in range(3))
                    < p["hbond_ca_cutoff_angstrom"]
                )
                batch, donor, acceptor = np.nonzero(eligible)
                values, singular = self._hbond_pairs(
                    oxygen[batch, 0, acceptor],
                    carbon[batch, 0, acceptor],
                    nitrogen[batch, donor, 0],
                    hydrogen[batch, donor, 0],
                    coupling,
                )
                # Match the dense path's donor-major layout and FP64 reduction order.
                scores = np.zeros((len(donors), len(coordinates), count)).transpose(1, 0, 2)
                scores[batch, donor, acceptor] = np.where(
                    values < p["hbond_cutoff_kcal_per_mole"], values, 0
                )
                invalid = singular | (norm[batch, donor, 0, 0] <= 0)
                total[batch[invalid]] = np.inf
            else:
                fused = (
                    self._cuda_hbond(coordinates, donors, hydrogen, norm, p, coupling)
                    if self._cuda_hbond is not None
                    else None
                )
                if fused is not None:
                    scores, invalid = fused
                    self._fused_hbond_chunks += 1
                else:
                    if self._cuda_hbond_status != "disabled":
                        self._dense_hbond_chunks += 1
                    if acceptors is None:
                        acceptors = xp.arange(count)
                    donor_ca = coordinates[:, :, 1][:, donors, None]
                    eligible = (abs(donors[:, None] - acceptors) >= 2) & (
                        xp.linalg.norm(donor_ca - ca, axis=-1) < p["hbond_ca_cutoff_angstrom"]
                    )
                    values, singular = self._hbond_pairs(
                        oxygen, carbon, nitrogen, hydrogen, coupling
                    )
                    scores = xp.where(
                        eligible & (values < p["hbond_cutoff_kcal_per_mole"]), values, 0
                    )
                    invalid = eligible & (singular | (norm[..., 0] <= 0))
                total = xp.where(invalid.any(axis=(1, 2)), xp.inf, total)
            # The pinned donor cap is two. A generic partition keeps that cap configurable.
            total += xp.partition(scores, limit - 1, axis=2)[:, :, :limit].sum(axis=(1, 2))
        return total / self._electrostatics.rt_kcal_per_mole

    def _restraint_inputs(self, restraints: tuple[DistanceRestraint, ...]):
        count = len(self.sequence)
        for item in restraints:
            if not (
                0 <= item.i < item.j < count
                and isfinite(item.target_angstrom)
                and item.target_angstrom > 0
                and isfinite(item.sigma_angstrom)
                and item.sigma_angstrom > 0
            ):
                raise ValueError("Invalid CASP Cα distance restraint")
        xp = self._xp
        return (
            xp.asarray([item.i for item in restraints], dtype=np.intp),
            xp.asarray([item.j for item in restraints], dtype=np.intp),
            xp.asarray([item.target_angstrom for item in restraints], dtype=np.float64),
            xp.asarray([item.sigma_angstrom for item in restraints], dtype=np.float64),
        )

    def _restraint_score(self, ca, inputs):
        i, j, target, sigma = inputs
        total = self._xp.zeros(len(ca), dtype=np.float64)
        for start in range(0, len(i), PAIR_CHUNK):
            block = slice(start, start + PAIR_CHUNK)
            r = self._pair_distances(ca, i[block], j[block])
            total += (0.5 * ((r - target[block]) / sigma[block]) ** 2).sum(axis=1)
        return total

    def evaluate(
        self,
        coordinates: FloatArray,
        centers: FloatArray,
        torsions: FloatArray,
        restraints: tuple[DistanceRestraint, ...] = (),
    ) -> FloatArray:
        """Evaluate a batch, returning one row of terms per candidate in input order."""
        count = len(self.sequence)
        if (
            coordinates.ndim != 4
            or coordinates.shape[1:] != (count, 4, 3)
            or centers.shape != (len(coordinates), count, 3)
            or torsions.shape != (len(coordinates), count, 2)
        ):
            raise ValueError("Invalid CASP scoring batch shape")
        if self._pool is None:
            return self._evaluate(coordinates, centers, torsions, restraints)
        with self._xp.cuda.using_allocator(self._pool.malloc):
            result = self._evaluate(coordinates, centers, torsions, restraints)
        # Total memory reserved at this point includes reusable temporaries but
        # excludes the GPU context and the persistent sequence-specific tables.
        self.peak_vram_bytes = max(self.peak_vram_bytes or 0, self._pool.total_bytes())
        return result

    def _evaluate(self, coordinates, centers, torsions, restraints):
        xp = self._xp
        inputs = self._restraint_inputs(restraints)
        scores = np.empty((len(coordinates), len(TERMS)), dtype=np.float64)
        for start in range(0, len(coordinates), BATCH_CHUNK):
            block = slice(start, start + BATCH_CHUNK)
            xyz = xp.asarray(coordinates[block], dtype=np.float64)
            centroids = xp.array(centers[block], dtype=np.float64, copy=True)
            angles = xp.asarray(torsions[block, 1:-1], dtype=np.float64)
            centroids[:, self._glycine] = xyz[:, self._glycine, 1]
            finite_geometry = xp.isfinite(xyz).all(axis=(1, 2, 3)) & xp.isfinite(centroids).all(
                axis=(1, 2)
            )
            steric = self._steric_score(xyz.reshape(len(xyz), -1, 3))
            values = xp.stack(
                (
                    xp.where(finite_geometry, steric, xp.inf),
                    self._contact_score(centroids),
                    self._electrostatic_score(xyz, centroids),
                    self._torsion_score(angles),
                    self._hbond_score(xyz),
                    self._restraint_score(xyz[:, :, 1], inputs),
                ),
                axis=1,
            )
            values = xp.where(xp.isfinite(values), values, xp.inf)
            scores[block] = values if xp is np else xp.asnumpy(values)
        return scores
