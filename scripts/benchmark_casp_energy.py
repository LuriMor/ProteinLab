"""Benchmark CPU and CUDA on identical synthetic backbone candidate batches."""

import argparse
import json
import platform
from math import radians
from statistics import median
from time import perf_counter

import numpy as np

from proteinlab.engine.casp.energy import TERMS, BatchEnergy, DistanceRestraint
from proteinlab.engine.geometry import Torsions, build_backbone


def fixture(count: int, batch: int):
    # This synthetic repeat exercises all score categories without benchmark structures.
    motif = "GMEKIVAPDRAQTRSFLNWCYH"
    sequence = (motif * (1 + count // len(motif)))[:count]
    rng = np.random.default_rng(20261206)
    xyz = np.empty((batch, count, 4, 3))
    centers = np.empty((batch, count, 3))
    angles = np.empty((batch, count, 2))
    for row in range(batch):
        phi, psi = (-130, 135) if row % 2 == 0 else (-62, -42)
        torsions = Torsions(
            (None, *np.deg2rad(phi + rng.uniform(-5, 5, count - 1))),
            (*np.deg2rad(psi + rng.uniform(-5, 5, count - 1)), None),
            (None,) + (radians(180),) * (count - 1),
        )
        model = build_backbone(sequence, torsions)
        xyz[row] = model.coordinates
        centers[row] = [
            model.coordinates[i, 1] if center is None else center
            for i, center in enumerate(model.sidechain_centers)
        ]
        angles[row] = np.column_stack((model.torsions.phi, model.torsions.psi))
    return sequence, (xyz, centers, angles), (DistanceRestraint(0, count - 1, 12, 3),)


def measure(scorer, inputs, restraints, repeats):
    result = scorer.evaluate(*inputs, restraints)
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        scorer.evaluate(*inputs, restraints)
        elapsed.append(perf_counter() - start)
    return result, median(elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[46, 77, 106])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32, 64])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if not all(n >= 2 for n in args.lengths) or min(*args.batches, args.repeats) < 1:
        parser.error("Each length must be at least 2, and batches and repeats must be positive")

    results = []
    for count in args.lengths:
        sequence, inputs, restraints = fixture(count, max(args.batches))
        cpu = BatchEnergy(sequence, "cpu")
        cuda = BatchEnergy(sequence, "cuda")
        for batch in args.batches:
            batch_inputs = tuple(array[:batch] for array in inputs)
            expected, cpu_seconds = measure(cpu, batch_inputs, restraints, args.repeats)
            actual, cuda_seconds = measure(cuda, batch_inputs, restraints, args.repeats)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            finite = np.isfinite(expected)
            results.append(
                {
                    "residues": count,
                    "batch": batch,
                    "cpu_ms": 1000 * cpu_seconds,
                    "cuda_ms": 1000 * cuda_seconds,
                    "cpu_candidates_per_second": batch / cpu_seconds,
                    "cuda_candidates_per_second": batch / cuda_seconds,
                    "cuda_speedup": cpu_seconds / cuda_seconds,
                    "valid_candidates": int(finite.all(axis=1).sum()),
                    "max_absolute_term_delta": float(
                        np.max(np.abs(actual[finite] - expected[finite]))
                    ),
                    "cuda_scoring_pool_peak_bytes": cuda.peak_vram_bytes,
                }
            )
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "numpy": np.__version__,
                "cupy": cuda._xp.__version__,
                "cuda_runtime": cuda._xp.cuda.runtime.runtimeGetVersion(),
                "terms": TERMS,
                "repeats": args.repeats,
                "cases": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
