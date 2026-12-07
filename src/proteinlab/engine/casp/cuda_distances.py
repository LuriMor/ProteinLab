"""Optionally use a qualified FP64 CUDA kernel for indexed Cartesian distances."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from cupy import ndarray as CudaArray

DistanceOrder = Literal["xyz", "xzy"]

# These are the measured runtime and shape envelope. Other configurations use CuPy's
# dense calculation rather than assuming that its reduction order is portable.
_VERIFIED_RUNTIME = ("14.2.0", 12090, 13020, "86")
_MAX_BATCH = 64
_MAX_SITES = 512
_MAX_PAIRS = 8192
_THREADS = 128

_INDEXED_DISTANCE_SOURCE = r"""
extern "C" __global__ void indexed_distance(
    const double* xyz, const long long* first, const long long* second, double* output,
    const long long batch, const long long sites, const long long pairs,
    const long long candidate_stride, const long long site_stride, const long long dim_stride,
    const long long first_stride, const long long second_stride, const int xzy
) {
    const long long slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= batch * pairs) return;
    const long long pair = slot % pairs;
    const long long offset = slot / pairs * candidate_stride;
    long long i = first[pair * first_stride];
    long long j = second[pair * second_stride];
    if (i < 0 || i >= sites) i = ((i % sites) + sites) % sites;
    if (j < 0 || j >= sites) j = ((j % sites) + sites) % sites;
    const long long left = offset + i * site_stride;
    const long long right = offset + j * site_stride;
    const double x = __dsub_rn(xyz[left], xyz[right]);
    const double y = __dsub_rn(xyz[left + dim_stride], xyz[right + dim_stride]);
    const double z = __dsub_rn(xyz[left + 2 * dim_stride], xyz[right + 2 * dim_stride]);
    const double xx = __dmul_rn(x, x);
    const double yy = __dmul_rn(y, y);
    const double zz = __dmul_rn(z, z);
    output[slot] = __dsqrt_rn(xzy ? __dadd_rn(__dadd_rn(xx, zz), yy)
                                 : __dadd_rn(__dadd_rn(xx, yy), zz));
}
"""


def _element_strides(array: CudaArray) -> tuple[int, ...]:
    return tuple(step // array.itemsize for step in array.strides)


def _matches_dense(expected: CudaArray, actual: CudaArray) -> bool:
    if expected.shape != actual.shape or expected.strides != actual.strides:
        return False
    reference, result = expected.get(), actual.get()
    finite = np.isfinite(reference)
    return (
        np.array_equal(np.isnan(reference), np.isnan(result))
        and np.array_equal(np.isposinf(reference), np.isposinf(result))
        and np.array_equal(np.isneginf(reference), np.isneginf(result))
        and np.array_equal(reference[finite].view(np.uint64), result[finite].view(np.uint64))
    )


@dataclass(slots=True)
class CudaIndexedDistances:
    """Return None when the caller should use its existing dense CUDA calculation."""

    _xp: ModuleType
    _kernel: Callable
    _accelerators: Callable[[], Sequence[int]]
    _startup_policy: tuple[int, tuple[int, ...]]
    order: DistanceOrder
    status: str = "ready"

    def _policy(self) -> tuple[int, tuple[int, ...]]:
        return int(self._xp.cuda.Device().id), tuple(self._accelerators())

    def _launch(
        self, xyz: CudaArray, i: CudaArray, j: CudaArray, order: DistanceOrder
    ) -> CudaArray:
        batch, sites, _ = xyz.shape
        pairs = len(i)
        result = self._xp.empty((batch, pairs), dtype=self._xp.float64)
        if result.size:
            self._kernel(
                ((result.size + _THREADS - 1) // _THREADS,),
                (_THREADS,),
                (
                    xyz,
                    i,
                    j,
                    result,
                    *map(
                        np.int64,
                        (
                            batch,
                            sites,
                            pairs,
                            *_element_strides(xyz),
                            *_element_strides(i),
                            *_element_strides(j),
                        ),
                    ),
                    np.int32(order == "xzy"),
                ),
            )
        return result

    def _qualifies(self) -> bool:
        xp = self._xp
        rng = np.random.default_rng(572918503)
        other_order: DistanceOrder = "xyz" if self.order == "xzy" else "xzy"
        distinguished = False
        for batch, pairs in ((1, 1), (1, 7), (8, 127), (32, 512), (_MAX_BATCH, _MAX_PAIRS)):
            raw = rng.normal(size=(batch, 128, 3)) * 2.0 ** rng.uniform(
                -14, 14, size=(batch, 128, 3)
            )
            # A near-cutoff distance and a nonfinite row complement the mixed magnitudes.
            raw[0, 0] = 0
            raw[0, 1] = [np.nextafter(8.0, -np.inf), 0, 0]
            raw[0, 2] = [np.nan, np.inf, 0]
            indices = np.arange(pairs, dtype=np.int64)
            i, j = xp.asarray(indices % 128), xp.asarray((indices * 13 + 1) % 128)
            regular = xp.asarray(raw)
            for xyz in (regular, xp.asarray(np.asfortranarray(raw)), regular[:, ::-1, ::-1]):
                delta = xyz[:, i] - xyz[:, j]
                expected = xp.sqrt((delta * delta).sum(axis=-1))
                if not _matches_dense(expected, self._launch(xyz, i, j, self.order)):
                    return False
                if not distinguished:
                    opposite = self._launch(xyz, i, j, other_order)
                    distinguished = not _matches_dense(expected, opposite)
        return distinguished and self._policy() == self._startup_policy

    def __call__(self, xyz: CudaArray, i: CudaArray, j: CudaArray) -> CudaArray | None:
        if self.status != "ready":
            return None
        if self._policy() != self._startup_policy:
            self.status = "accelerator_or_device_changed"
            return None
        if (
            not all(isinstance(array, self._xp.ndarray) for array in (xyz, i, j))
            or not all(array.device.id == self._startup_policy[0] for array in (xyz, i, j))
            or xyz.ndim != 3
            or xyz.shape[2] != 3
            or xyz.dtype != self._xp.float64
            or not 1 <= len(xyz) <= _MAX_BATCH
            or not 1 <= xyz.shape[1] <= _MAX_SITES
            or i.ndim != 1
            or j.ndim != 1
            or i.dtype != self._xp.int64
            or j.dtype != self._xp.int64
            or not len(i) == len(j) <= _MAX_PAIRS
            or any(array.data.ptr % array.itemsize for array in (xyz, i, j))
            or any(step % array.itemsize for array in (xyz, i, j) for step in array.strides)
        ):
            return None

        result = self._launch(xyz, i, j, self.order)
        if self._policy() != self._startup_policy:
            self.status = "accelerator_or_device_changed"
            return None
        return result


@dataclass(frozen=True, slots=True)
class _CudaReductionPolicy:
    device_id: int
    active: tuple[int, ...]
    read: Callable[[], Sequence[int]]
    indexed_order: DistanceOrder


def _verified_cuda_policy(xp: ModuleType) -> tuple[_CudaReductionPolicy | None, str]:
    if xp.__name__ != "cupy":
        return None, "not_cuda"
    try:
        from cupy._core import _accelerator

        device = xp.cuda.Device()
        runtime = (
            xp.__version__,
            xp.cuda.runtime.runtimeGetVersion(),
            xp.cuda.runtime.driverGetVersion(),
            str(device.compute_capability),
        )
        get_accelerators = _accelerator.get_reduction_accelerators
        active = tuple(get_accelerators())
    except (AttributeError, ImportError, OSError, RuntimeError):
        return None, "unsupported_runtime"
    if runtime != _VERIFIED_RUNTIME:
        return None, "unsupported_runtime"
    order: DistanceOrder
    if active == (int(_accelerator.ACCELERATOR_CUB),):
        order = "xyz"
    elif not active:
        order = "xzy"
    else:
        return None, "unsupported_reduction"
    return _CudaReductionPolicy(int(device.id), active, get_accelerators, order), "ready"


def create_cuda_indexed_distances(xp: ModuleType) -> tuple[CudaIndexedDistances | None, str]:
    """Qualify an explicitly requested CUDA kernel, with a reason for declining it."""
    policy, status = _verified_cuda_policy(xp)
    if policy is None:
        return None, status
    try:
        kernel = xp.RawKernel(
            _INDEXED_DISTANCE_SOURCE, "indexed_distance", options=("--fmad=false",)
        )
        qualified = CudaIndexedDistances(
            xp, kernel, policy.read, (policy.device_id, policy.active), policy.indexed_order
        )
        if not qualified._qualifies():
            return None, "qualification_failed"
    except (OSError, RuntimeError, ValueError, xp.cuda.compiler.CompileException):
        return None, "qualification_failed"
    return qualified, qualified.status
