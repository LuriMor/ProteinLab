"""Compare sequential and prefix backbone stages on identical synthetic batches."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from proteinlab.engine.casp.coordinates import BatchBackbone
from proteinlab.engine.casp.energy import BatchEnergy
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone

MOTIF = "GMEKIVAPDRAQTRSFLNWCYH"


def benchmark(length: int, batch: int, repeats: int, cuda: bool) -> dict:
    sequence = (MOTIF * (1 + length // len(MOTIF)))[:length]
    rng = np.random.default_rng(20261206)
    angles = np.broadcast_to(
        np.deg2rad([(-130, 135), (-62, -42)])[np.arange(batch)[:, None] % 2], (batch, length, 2)
    ).copy()
    angles += np.deg2rad(rng.uniform(-5, 5, size=angles.shape))
    sequential = BatchBackbone(sequence)
    cpu = BatchEnergy(sequence, "cpu")
    xp = BatchEnergy(sequence, "cuda")._xp if cuda else np

    def evaluate(builder, scorer):
        coordinates, centers = builder.coordinates(angles)
        scores = scorer.evaluate(coordinates, centers, angles)
        ca = coordinates[:, :, 1]
        if scorer.device == "cuda" and not isinstance(ca, np.ndarray):
            ca = xp.asnumpy(ca)
        return ca, scores

    solvers = {
        "sequential_cpu": (sequential, cpu),
        "parallel_cpu": (ParallelBackbone(sequence), cpu),
    }
    if cuda:
        gpu = BatchEnergy(sequence, "cuda")
        solvers.update(
            sequential_cuda=(sequential, gpu),
            parallel_cuda=(ParallelBackbone(sequence, xp), gpu),
        )
    expected_ca, expected_scores = evaluate(*solvers["sequential_cpu"])
    coordinates, centroids = sequential.coordinates(angles)
    times = {name: [] for name in solvers}
    parity = {}
    for name, (builder, scorer) in solvers.items():
        observed_ca, observed_scores = evaluate(builder, scorer)
        observed_xyz, observed_centers = builder.coordinates(angles)
        if scorer.device == "cuda" and not isinstance(observed_xyz, np.ndarray):
            observed_xyz, observed_centers = xp.asnumpy(observed_xyz), xp.asnumpy(observed_centers)
        np.testing.assert_allclose(observed_xyz, coordinates, atol=1e-10, rtol=0)
        np.testing.assert_allclose(observed_centers, centroids, atol=1e-10, rtol=0)
        np.testing.assert_allclose(observed_ca, expected_ca, atol=1e-10, rtol=0)
        np.testing.assert_allclose(observed_scores, expected_scores, atol=2e-10, rtol=1e-11)
        valid = np.isfinite(expected_scores)
        parity[name] = {
            "max_coordinate_delta_angstrom": float(np.max(np.abs(observed_xyz - coordinates))),
            "max_center_delta_angstrom": float(np.max(np.abs(observed_centers - centroids))),
            "max_finite_score_delta": float(
                np.max(np.abs(observed_scores[valid] - expected_scores[valid]))
            ),
        }

    for repeat in range(repeats):
        order = list(solvers) if repeat % 2 == 0 else list(reversed(solvers))
        for name in order:
            start = perf_counter()
            evaluate(*solvers[name])
            times[name].append(1e3 * (perf_counter() - start))
    return {
        "length": length,
        "batch": batch,
        "valid_models": int(np.isfinite(expected_scores).all(axis=1).sum()),
        "times_ms": times,
        "median_ms": {name: median(values) for name, values in times.items()},
        "parity": parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=(46, 77, 106, 128))
    parser.add_argument("--batches", type=int, nargs="+", default=(8, 16, 32))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if min(args.batches) < 1 or args.repeats < 1 or min(args.lengths) < 4:
        parser.error("Use positive batches/repeats and lengths of at least four")
    print(
        json.dumps(
            {
                "cases": [
                    benchmark(length, batch, args.repeats, args.cuda)
                    for length in args.lengths
                    for batch in args.batches
                ],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
