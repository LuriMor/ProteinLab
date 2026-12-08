"""Load and verify the molecular evaluator's versioned scientific inputs."""

import gzip
import json
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from importlib.resources import files
from os import environ
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.scientific_storage import READ_OVERRIDE, scientific_asset

DATA = files("proteinlab.engine").joinpath("data")
MJ_FILE = (
    scientific_asset(".local/science/mj1996-table3.json")
    if READ_OVERRIDE
    else Path(__file__).resolve().parents[3] / ".local/science/mj1996-table3.json"
)
RAMA_ASSET_NAME = "rama-top2018-counts.json.gz"
SCORE_VERSION = "reduced-backbone-centroid-v1"


class ScoreDataUnavailable(ValueError):
    """A required, pinned scientific data file is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class ScoreData:
    parameters: dict
    mj_order: str
    mj_rt: NDArray[np.float64]
    rama_probabilities: dict[str, NDArray[np.float64]]
    dataset_versions: dict[str, str]


def _checked(content: bytes, expected: str, label: str) -> bytes:
    if sha256(content).hexdigest() != expected:
        raise ScoreDataUnavailable(f"{label} differs from its pinned checksum")
    return content


@cache
def score_parameters() -> tuple[dict, str]:
    """Read source-versioned constants independently of the local MJ table."""
    raw = DATA.joinpath("energy-parameters.json").read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


@cache
def score_data() -> ScoreData:
    try:
        sources = json.loads(DATA.joinpath("energy-sources.json").read_bytes())
        parameters, parameters_sha = score_parameters()
        mj_source = Path(environ.get("PROTEINLAB_MJ_DATA", MJ_FILE)).read_bytes()
        rama = DATA.joinpath(RAMA_ASSET_NAME).read_bytes()
    except OSError as error:
        raise ScoreDataUnavailable(
            "Required score data are missing; run scripts/acquire_phase5_data.py --mj-only --download"
        ) from error
    mj_meta = sources["miyazawa_jernigan"]
    rama_meta = sources["rama_density"]
    upper = (
        np.asarray(
            json.loads(_checked(mj_source, mj_meta["artifact_sha256"], "MJ Table 3")),
            dtype=np.float64,
        )
        / 100.0
    )
    if upper.shape != (210,):
        raise ScoreDataUnavailable("Expected 210 upper-triangle entries for MJ")
    matrix = np.empty((20, 20), dtype=np.float64)
    first, second = np.triu_indices(20)
    matrix[first, second] = upper
    matrix[second, first] = upper
    matrix.setflags(write=False)

    empirical = json.loads(
        gzip.decompress(_checked(rama, rama_meta["artifact_sha256"], "Rama counts"))
    )
    size = 360 // empirical["grid_degrees"]
    tables = {}
    for category, values in empirical["counts"].items():
        counts = np.asarray(values, dtype=np.float64)
        if (
            counts.shape != (size, size)
            or int(counts.sum()) != rama_meta["category_counts"][category]
        ):
            raise ScoreDataUnavailable(f"Invalid empirical counts for {category}")
        prior = parameters["rama_total_dirichlet_mass"] / counts.size
        posterior = (counts + prior) / (counts.sum() + parameters["rama_total_dirichlet_mass"])
        posterior.setflags(write=False)
        tables[category] = posterior
    return ScoreData(
        parameters,
        mj_meta["order"],
        matrix,
        tables,
        {
            "mj1996_table3": mj_meta["artifact_sha256"],
            "top2018_rama": rama_meta["artifact_sha256"],
            "score_parameters": parameters_sha,
        },
    )
