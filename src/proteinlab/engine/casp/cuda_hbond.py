"""Optional FP64 CUDA fusion of the DSSP pair gate and interaction values."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from proteinlab.engine.casp.cuda_distances import _element_strides, _verified_cuda_policy

if TYPE_CHECKING:
    from cupy import ndarray as CudaArray

_THREADS = 128
_MAX_BATCH = 64
_MAX_RESIDUES = 128
_MAX_PAIRS = 8192

_HBOND_SOURCE = r"""
extern "C" {

__device__ __forceinline__ double norm_xzy(
    const double* left, const long long dl,
    const double* right, const long long dr
) {
    const double x = __dsub_rn(left[0], right[0]);
    const double y = __dsub_rn(left[dl], right[dr]);
    const double z = __dsub_rn(left[2 * dl], right[2 * dr]);
    return __dsqrt_rn(__dadd_rn(__dadd_rn(__dmul_rn(x, x), __dmul_rn(z, z)), __dmul_rn(y, y)));
}

__device__ __forceinline__ double inv_or_one(const double distance) {
    return __ddiv_rn(1., distance > 0. ? distance : 1.);
}

__global__ void hbond_pair_scores(
    const double* xyz, const long long* donors, const double* hydrogen, const double* norms,
    double* scores, bool* invalid,
    const long long batch, const long long residues, const long long donor_count,
    const long long xb, const long long xr, const long long xa, const long long xc,
    const long long donor_stride,
    const long long hb, const long long hd, const long long hc,
    const long long nb, const long long nd,
    const double ca_cutoff, const double coupling, const double floor_value, const double energy_cutoff
) {
    const long long slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= batch * residues * donor_count) return;
    const long long acceptor = slot % residues;
    const long long di = slot / residues % donor_count;
    const long long row = slot / (residues * donor_count);
    const long long donor = donors[di * donor_stride];
    const long long sep = donor - acceptor;
    const double* x_d = xyz + row * xb + donor * xr;
    const double* x_a = xyz + row * xb + acceptor * xr;
    if ((sep > -2 && sep < 2) || !(norm_xzy(x_d + xa, xc, x_a + xa, xc) < ca_cutoff)) {
        scores[slot] = 0.;
        invalid[slot] = false;
        return;
    }

    const double* h = hydrogen + row * hb + di * hd;
    const double a = norm_xzy(x_a + 3 * xa, xc, x_d, xc);
    const double b = norm_xzy(x_a + 2 * xa, xc, h, hc);
    const double c = norm_xzy(x_a + 3 * xa, xc, h, hc);
    const double d = norm_xzy(x_a + 2 * xa, xc, x_d, xc);
    invalid[slot] = norms[row * nb + di * nd] <= 0. || a <= 0. || b <= 0. || c <= 0. || d <= 0.;
    const double term = __dsub_rn(__dsub_rn(__dadd_rn(inv_or_one(a), inv_or_one(b)), inv_or_one(c)), inv_or_one(d));
    const double value = __dmul_rn(coupling, term);
    const double bounded = value < floor_value ? floor_value : value;
    scores[slot] = bounded < energy_cutoff ? bounded : 0.;
}

}
"""


@dataclass(slots=True)
class CudaHbondPairs:
    """Score a dense donor chunk or return None for the original CuPy calculation."""

    _xp: ModuleType
    _kernel: Callable
    _accelerators: Callable[[], Sequence[int]]
    _startup_policy: tuple[int, tuple[int, ...]]
    status: str = "ready"

    def _policy(self) -> tuple[int, tuple[int, ...]]:
        return int(self._xp.cuda.Device().id), tuple(self._accelerators())

    def _launch(self, xyz, donors, hydrogen, norm, parameters, coupling):
        hydrogen = hydrogen[:, :, 0, :]
        norm = norm[:, :, 0, 0]
        batch, residues, _, _ = xyz.shape
        shape = (batch, len(donors), residues)
        scores = self._xp.empty(shape, dtype=self._xp.float64)
        invalid = self._xp.empty(shape, dtype=self._xp.bool_)
        self._kernel(
            ((scores.size + _THREADS - 1) // _THREADS,),
            (_THREADS,),
            (
                xyz,
                donors,
                hydrogen,
                norm,
                scores,
                invalid,
                *map(
                    np.int64,
                    (
                        batch,
                        residues,
                        len(donors),
                        *_element_strides(xyz),
                        *_element_strides(donors),
                        *_element_strides(hydrogen),
                        *_element_strides(norm),
                    ),
                ),
                np.float64(parameters["hbond_ca_cutoff_angstrom"]),
                np.float64(coupling),
                np.float64(parameters["hbond_floor_kcal_per_mole"]),
                np.float64(parameters["hbond_cutoff_kcal_per_mole"]),
            ),
        )
        return scores, invalid

    def __call__(
        self,
        xyz: CudaArray,
        donors: CudaArray,
        hydrogen: CudaArray,
        norm: CudaArray,
        parameters: Mapping[str, float],
        coupling: float,
    ) -> tuple[CudaArray, CudaArray] | None:
        if self.status != "ready":
            return None
        if self._policy() != self._startup_policy:
            self.status = "accelerator_or_device_changed"
            return None
        xp = self._xp
        arrays = (xyz, donors, hydrogen, norm)
        if (
            not all(isinstance(array, xp.ndarray) for array in arrays)
            or not all(array.device.id == self._startup_policy[0] for array in arrays)
            or not (xyz.ndim == 4 and xyz.shape[2:] == (4, 3))
            or not all(array.dtype == xp.float64 for array in (xyz, hydrogen, norm))
            or not 1 <= len(xyz) <= _MAX_BATCH
            or not 1 <= xyz.shape[1] <= _MAX_RESIDUES
            or donors.ndim != 1
            or donors.dtype != xp.int64
            or not 1 <= len(donors) <= xyz.shape[1]
            or len(donors) * xyz.shape[1] > _MAX_PAIRS
            or hydrogen.shape != (len(xyz), len(donors), 1, 3)
            or norm.shape != (len(xyz), len(donors), 1, 1)
            or any(array.data.ptr % array.itemsize for array in arrays)
            or any(step % array.itemsize for array in arrays for step in array.strides)
        ):
            return None
        # Donors are generated by the scorer from the matching sequence and are in range.
        result = self._launch(xyz, donors, hydrogen, norm, parameters, coupling)
        if self._policy() != self._startup_policy:
            self.status = "accelerator_or_device_changed"
            return None
        return result

    def _qualifies(self, parameters: Mapping[str, float], dense_pairs: Callable) -> bool:
        xp = self._xp
        coupling = (
            parameters["hbond_coulomb_kcal_angstrom_per_mole"]
            * parameters["hbond_carbonyl_charge_e"]
            * parameters["hbond_donor_charge_e"]
        )

        def matches(xyz, donors, edge_checks=False):
            ca, carbon, oxygen = (xyz[:, None, :, atom] for atom in (1, 2, 3))
            donor_ca = xyz[:, :, 1][:, donors, None]
            nitrogen = xyz[:, :, 0][:, donors, None]
            direction = (xyz[:, :, 2] - xyz[:, :, 3])[:, donors - 1, None]
            norm = xp.linalg.norm(direction, axis=-1, keepdims=True)
            hydrogen = nitrogen + direction * (
                parameters["hbond_virtual_nh_angstrom"] / xp.where(norm > 0, norm, 1)
            )
            eligible = (abs(donors[:, None] - xp.arange(xyz.shape[1])) >= 2) & (
                xp.linalg.norm(donor_ca - ca, axis=-1) < parameters["hbond_ca_cutoff_angstrom"]
            )
            values, singular = dense_pairs(oxygen, carbon, nitrogen, hydrogen, coupling)
            expected_invalid = eligible & (singular | (norm[..., 0] <= 0))
            cutoffs = (parameters["hbond_cutoff_kcal_per_mole"],)
            if edge_checks:
                energies = values[eligible & ~expected_invalid & (values < 0)].get()
                if not len(energies):
                    return False
                edge = energies[0]
                cutoffs += (np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf))
            for cutoff in cutoffs:
                expected = xp.where(eligible & (values < cutoff), values, 0)
                scores, invalid = self._launch(
                    xyz,
                    donors,
                    hydrogen,
                    norm,
                    {**parameters, "hbond_cutoff_kcal_per_mole": cutoff},
                    coupling,
                )
                if (
                    expected.strides != scores.strides
                    or expected_invalid.strides != invalid.strides
                    or not np.array_equal(
                        expected.get().view(np.uint64), scores.get().view(np.uint64)
                    )
                    or not np.array_equal(expected_invalid.get(), invalid.get())
                ):
                    return False
            return True

        rng = np.random.default_rng(5912467)
        # Confirm x/z/y association with a test that distinguishes the x/y/z alternative.
        vectors = rng.normal(size=(8, 31, 3)) * 2.0 ** rng.uniform(-20, 20, size=(8, 31, 3))
        x, y, z = np.moveaxis(vectors * vectors, -1, 0)
        expected = np.sqrt((x + z) + y)
        if np.array_equal(expected, np.sqrt((x + y) + z)) or not np.array_equal(
            expected.view(np.uint64),
            xp.linalg.norm(xp.asarray(vectors), axis=-1).get().view(np.uint64),
        ):
            return False

        cutoff = parameters["hbond_ca_cutoff_angstrom"]
        edges = np.zeros((4, 4, 4, 3))
        edges[:, :, 1, 0] = [0, 100, cutoff, 300]
        edges[:, :, 2, 2] = 1
        edges[0, 2, 1, 0] = np.nextafter(cutoff, np.inf)
        edges[2:, 2, 1, 0] = np.nextafter(cutoff, -np.inf)
        edges[3, 2, 0, 2] = 2
        edges[3, 1, 2, 2] = 0
        if not matches(xp.asarray(edges), xp.arange(1, 4, dtype=xp.int64)):
            return False
        for batch, residues, count in ((1, 35, 34), (8, 77, 76), (32, 128, 64)):
            raw = rng.normal(0, 2, size=(batch, residues, 4, 3))
            raw[0, -1, 0] = (np.nan, np.inf, 0)
            xyz = xp.asarray(raw)
            donors = xp.arange(1, count + 1, dtype=xp.int64)
            for coordinates in (xyz, xp.asarray(np.asfortranarray(raw)), xyz[::-1, :, :, ::-1]):
                if not matches(coordinates, donors, edge_checks=residues == 35):
                    return False
        return self._policy() == self._startup_policy


def create_cuda_hbond_pairs(
    xp: ModuleType, parameters: Mapping[str, float], dense_pairs: Callable
) -> tuple[CudaHbondPairs | None, str]:
    """Qualify the requested fusion for the verified runtime and reduction policy."""
    policy, status = _verified_cuda_policy(xp)
    if policy is None:
        return None, status
    try:
        kernel = xp.RawKernel(_HBOND_SOURCE, "hbond_pair_scores", options=("--fmad=false",))
        qualified = CudaHbondPairs(xp, kernel, policy.read, (policy.device_id, policy.active))
        if not qualified._qualifies(parameters, dense_pairs):
            return None, "qualification_failed"
    except (OSError, RuntimeError, ValueError, xp.cuda.compiler.CompileException):
        return None, "qualification_failed"
    return qualified, qualified.status
