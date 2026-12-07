"""Fuse geometry-only learned nonlocal distances into a screened donor metric."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.casp.broad_rank import prepare_rank
from proteinlab.engine.casp.orientation import beta_coordinates, local_beta_offsets
from proteinlab.engine.casp.pair_geometry import PairGeometryGuide
from proteinlab.research.fragment_metric import MIN_SUPPORT
from proteinlab.research.fragment_metric_packet import (
    MAX_FRAGMENT_METRIC_WEIGHT,
    PreparedFragmentMetric,
    pack_fragment_metric,
    read_fragment_metric,
)

LOCAL_FRAGMENT_SPAN = 20


def fuse_nonlocal_fragment_metric(
    donor: PreparedFragmentMetric,
    guide: PairGeometryGuide,
    donor_frames: Callable[[int, int], NDArray[np.float64] | None],
) -> tuple[PreparedFragmentMetric, dict]:
    """Build a Hybrid packet with donor local geometry and calibrated nonlocal evidence.

    For each eligible pair, the callback supplies zero or more N/Cα/C frames
    shaped [observations, 2, 3, 3], with at most one independent observation
    per donor PDB. The caller binds those observations to the screened input
    bank. A pair with fewer than four usable donor frames keeps its old value.
    """
    sequence = donor.sequence
    if guide.sequence != sequence:
        raise ValueError("Learned geometry and donor metric must match the exact query")
    broad = prepare_rank(guide)
    if broad is None:
        raise ValueError("Learned geometry supplies no confident distance predictions")

    distance = donor.expected.copy()
    weight = donor.weight.copy()
    offsets = local_beta_offsets(sequence)
    long_edges = np.flatnonzero(
        (broad.second - broad.first >= LOCAL_FRAGMENT_SPAN)
        & (donor.support[broad.first, broad.second] >= MIN_SUPPORT)
    )
    updated = 0
    for k in long_edges:
        i, j = int(broad.first[k]), int(broad.second[k])
        raw = donor_frames(i, j)
        if raw is None:
            continue
        frames = np.asarray(raw, dtype=np.float64)
        if (
            frames.ndim != 4
            or frames.shape[1:] != (2, 3, 3)
            or len(frames) > donor.support[i, j]
            or not np.isfinite(frames).all()
        ):
            raise ValueError(f"Invalid donor backbone observations for pair ({i}, {j})")
        beta, valid = beta_coordinates(np, frames, offsets[[i, j]])
        usable = valid.all(axis=1)
        if np.count_nonzero(usable) < MIN_SUPPORT:
            continue
        observed_ca = np.linalg.norm(frames[usable, 1, 1] - frames[usable, 0, 1], axis=1)
        observed_cb = np.linalg.norm(beta[usable, 1] - beta[usable, 0], axis=1)
        offsets_ca = observed_ca - observed_cb
        center = float(np.median(offsets_ca))
        spread = float(1.4826 * np.median(np.abs(offsets_ca - center)))
        # The broad learned precision already includes the calibrated variance floor.
        projected_weight = 1 / (1 / broad.weights[k] + spread**2)
        projected_distance = max(4.0, float(broad.expected[k] + center))
        total_weight = donor.weight[i, j] + projected_weight
        distance[i, j] = distance[j, i] = (
            donor.expected[i, j] * donor.weight[i, j] + projected_distance * projected_weight
        ) / total_weight
        weight[i, j] = weight[j, i] = min(total_weight, MAX_FRAGMENT_METRIC_WEIGHT)
        updated += 1

    if not updated:
        raise ValueError("No nonlocal learned pair could be calibrated against screened donors")
    result = read_fragment_metric(
        sequence, pack_fragment_metric(sequence, distance, weight, donor.support, donor.signs)
    )
    return result, {
        "mode": "Hybrid",
        "policy": "donor-local-learned-nonlocal-calpha-v1",
        "donor_metric_sha256": donor.packet_sha256,
        "fused_metric_sha256": result.packet_sha256,
        "minimum_nonlocal_separation": LOCAL_FRAGMENT_SPAN,
        "nominated_pairs": len(long_edges),
        "calibrated_pairs": updated,
    }
