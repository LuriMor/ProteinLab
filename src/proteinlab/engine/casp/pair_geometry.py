"""Sparse distance and angular likelihoods from a geometry-only prediction."""

from io import BytesIO
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np

from proteinlab.engine.casp.orientation import SparseOrientation

if TYPE_CHECKING:
    from types import ModuleType

OUTPUT_BINS = {"dist": 37, "omega": 25, "phi": 13, "theta": 25}
DISTANCE_CENTERS = 2.25 + 0.5 * np.arange(36)
PAIR_GEOMETRY_POLICY = "sparse-trrosetta-pair-distributions-v1"
TRROSETTA_MODEL_SHA256 = "5c3a845b42e6aef5b36e84216c5433b8f0cd7a7cb4931db43f7df9934e121498"
TRROSETTA_MODEL = "trRosetta v1"
MAX_PACKET_BYTES = 10 * 1024 * 1024


class PairGeometryGuide:
    def __init__(self, sequence: str, distributions: dict[str, np.ndarray]) -> None:
        n = len(sequence)
        for name, bins in OUTPUT_BINS.items():
            data = distributions[name]
            if (
                data.shape != (n, n, bins)
                or data.dtype.kind != "f"
                or not np.isfinite(data).all()
                or (data < 0).any()
                or not np.allclose(data.sum(axis=-1), 1, atol=5e-5, rtol=0)
            ):
                raise ValueError(f"Invalid trRosetta {name} probability tensor")
        i, j = np.triu_indices(n, 6)
        # Bin zero represents the tail outside the modeled distance range.
        dist = distributions["dist"].astype(np.float64, copy=False)
        probability = 0.5 * (dist[i, j, 1:] + dist[j, i, 1:])
        mass = probability[:, DISTANCE_CENTERS < 12].sum(axis=1)
        order = np.lexsort((j, i, -mass))
        selected = order[mass[order] >= 0.5][: 2 * n]
        p = probability[selected]
        self.sequence = sequence
        self.distance_distributions = distributions["dist"]
        self.pairs = np.stack((i[selected], j[selected]), axis=1)
        if len(self.pairs) < 4:
            raise ValueError("Learned pair geometry supplies fewer than four supported pairs")
        # The source radial reference has exponent 1.57. We zero each
        # interpolant at its farthest knot and cap it outside that range.
        radial_reference = (DISTANCE_CENTERS / DISTANCE_CENTERS[-1]) ** 1.57
        log_ratio = -np.log((p + 1e-4) / ((p[:, -1:] + 1e-4) * radial_reference))
        self.distance_table = log_ratio - log_ratio[:, -1:]
        self.angular_distributions = {
            name: distributions[name] for name in ("omega", "theta", "phi")
        }

    def compile(self, xp: "ModuleType" = np):
        angular = SparseOrientation(self.sequence, self.pairs, **self.angular_distributions, xp=xp)
        first, second = xp.asarray(self.pairs).T
        table = xp.asarray(self.distance_table)
        pair_rows = xp.arange(len(first))

        def score(xyz):
            cb, _ = angular.beta_coordinates(xyz)
            separation = xp.linalg.norm(cb[:, second] - cb[:, first], axis=-1)
            bins = (separation - DISTANCE_CENTERS[0]) / 0.5
            pos = xp.clip(bins, 0, len(DISTANCE_CENTERS) - 1 - 1e-12)
            left = pos.astype(xp.intp)
            mix = pos - left
            distance = (1 - mix) * table[pair_rows, left] + mix * table[pair_rows, left + 1]
            distance += xp.maximum(0, -bins)
            return distance.sum(axis=1) + angular.evaluate(xyz, cb=cb)

        return score


def read_pair_geometry(sequence: str, payload: bytes) -> PairGeometryGuide:
    if len(payload) > MAX_PACKET_BYTES:
        raise ValueError("Learned geometry packet exceeds its size limit")
    expected = {f"{name}.npy" for name in OUTPUT_BINS}
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if (
            len(members) != len(expected)
            or {member.filename for member in members} != expected
            or sum(member.file_size for member in members) > MAX_PACKET_BYTES
        ):
            raise ValueError(
                "Learned geometry packet must contain only the four probability tensors"
            )
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        return PairGeometryGuide(sequence, {name: archive[name] for name in OUTPUT_BINS})
