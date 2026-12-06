"""Compare fixed Cartesian and idealized centroids on frozen Villin and Trp-cage decoys."""

import json
from dataclasses import dataclass
from hashlib import sha256

import mdtraj
import numpy as np
from audit_beta_motifs import assign_dssp
from audit_classical_energy import (
    EVIDENCE,
    LIBRARY,
    OUT,
    PRIOR,
    SOURCE,
    TOOLS,
    fixed_model,
    read_backbone,
)
from audit_rosetta_cartesian_import import (
    load_fixed_score_inputs,
    map_centroid_records,
    score_fixed_centroid,
)
from audit_rosetta_centroid_scores import STAGE_WEIGHT_HASHES
from benchmark_sampling import digest, gdt_score, measure, write_json
from scipy.stats import spearmanr

from proteinlab.engine.geometry import extract_torsions
from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.research.rosetta_centroid_geometry import (
    build_centroid_pose,
    load_centroid_geometry,
)

WORK = EVIDENCE / "rosetta-fixed-decoys-v1"
PROTOCOL_SHA256 = "1694d892d161d382f81fa76568ca3417339b71f837168c8ad1469a0560bc16b8"
DSSP_TO_CENTROID = str.maketrans("HBEGITS ", "HEEHHLLL")
ATOMS = ("N", "CA", "C", "O")
ARMS = ("cartesian", "idealized")
TIE = 1e-10


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    role: str
    backbone: np.ndarray


def candidates(target, sequence, native, geometry, archives, stock_rows):
    ideal_extended = build_centroid_pose(sequence, geometry=geometry).backbone_coordinates
    near = fixed_model(sequence, native, nonplanar=True).coordinates
    distorted = native.copy()
    distorted[5, 0, 0] += 0.5
    rows = [
        Candidate("experimental", "experimental", native),
        Candidate("near_native", "near_native_stock_rebuild", near),
        Candidate("extended", "extended", ideal_extended),
        Candidate("distorted_N6", "distorted", distorted),
    ]
    for name, expected_sha256 in archives.items():
        if stock_rows[name]["kind"] == "phase09_archive":
            path = LIBRARY / name / "backbone.mmcif"
            if digest(path) != expected_sha256:
                raise ValueError(f"Changed archive input {path}")
            observed, xyz = read_backbone(path, range(1, len(sequence) + 1))
            if observed != sequence:
                raise ValueError(f"Unexpected residue map in {path}")
        else:
            path = PRIOR / "villin-capacity" / f"{name}.npz"
            if target != "1VII" or digest(path) != expected_sha256:
                raise ValueError(f"Changed capacity input {path}")
            with np.load(path, allow_pickle=False) as saved:
                xyz = saved["selected"]
        rows.append(Candidate(name, "archived_decoy", xyz))
    return rows


def agreement(sequence, xyz, reference):
    ca = xyz[:, 1]
    tm = _tm_score_ca(ca, reference, len(sequence), TOOLS / "USalign").score
    return measure(sequence, ca, reference, tm, gdt_score(ca, reference, TOOLS / "TMscore"))


def score_rows(rows, sequence, geometry, reference, inputs):
    output = {}
    assignments = assign_dssp(mdtraj, sequence, [row.backbone for row in rows])
    for row, dssp in zip(rows, assignments, strict=True):
        labels = dssp.translate(DSSP_TO_CENTROID)
        pose = map_centroid_records(
            sequence,
            [dict(zip(ATOMS, residue, strict=True)) for residue in row.backbone],
            geometry,
            switch_sidechains=True,
        )
        if not np.array_equal(pose.backbone_coordinates, row.backbone):
            raise ValueError(f"Cartesian mapping moved observed atoms on {row.name}")
        rebuilt = build_centroid_pose(sequence, extract_torsions(row.backbone), geometry=geometry)
        observed_agreement = agreement(sequence, row.backbone, reference)
        arm_scores = {}
        for arm, centroid in (("cartesian", pose), ("idealized", rebuilt)):
            arm_scores[arm] = score_fixed_centroid(centroid, geometry, labels, **inputs)
            arm_scores[arm]["experimental_agreement"] = (
                observed_agreement
                if arm == "cartesian"
                else agreement(sequence, centroid.backbone_coordinates, reference)
            )
        output[row.name] = {
            "role": row.role,
            "input_backbone_float64_sha256": sha256(
                np.asarray(row.backbone, dtype="<f8").tobytes()
            ).hexdigest(),
            "DSSP_original": dssp,
            "fixed_centroid_labels": labels,
            "arms": arm_scores,
        }
    return output


def ranking(rows, arms, stage):
    archive = [name for name, row in rows.items() if row["role"] == "archived_decoy"]
    tm = np.array(
        [rows[name]["arms"]["cartesian"]["experimental_agreement"]["tm_score"] for name in archive]
    )
    oracle_index = int(np.argmax(tm))
    result = {
        "best_archived_by_input_tm": archive[oracle_index],
        "best_archived_input_tm": float(tm[oracle_index]),
    }
    for arm in arms:
        scores = {
            name: row["arms"][arm]["weighted_stage_scores"][stage] for name, row in rows.items()
        }
        values = np.array([scores[name] for name in archive])
        ranked = np.flatnonzero(values <= values.min() + TIE)
        scored_tm = [
            rows[archive[i]]["arms"][arm]["experimental_agreement"]["tm_score"] for i in ranked
        ]
        control_ranks = {
            name: int(np.count_nonzero(values < scores[name] - TIE))
            for name in rows
            if name not in archive
        }
        result[arm] = {
            "top_ranked_models": [archive[i] for i in ranked],
            "top_input_tm_min": float(tm[ranked].min()),
            "top_input_tm_max": float(tm[ranked].max()),
            "top_scored_tm_min": min(scored_tm),
            "top_scored_tm_max": max(scored_tm),
            "archive_score_input_tm_spearman": (
                None
                if np.ptp(values) <= TIE or np.ptp(tm) == 0
                else float(spearmanr(values, tm).statistic)
            ),
            "archived_decoys_strictly_lower_than_control": control_ranks,
            "oracle_energy_rank": int(np.count_nonzero(values < values[oracle_index] - TIE)) + 1,
        }
    return result


def stage4_comparison(rows, rank, weights):
    """Explain the fixed existing order in weighted units using the scored coordinates."""
    oracle = rank["best_archived_by_input_tm"]
    result = {}
    for arm in ARMS:
        baseline = rows[oracle]["arms"][arm]
        output = []
        for name in rank[arm]["top_ranked_models"]:
            winner = rows[name]["arms"][arm]
            score_difference = (
                winner["weighted_stage_scores"]["score3"]
                - baseline["weighted_stage_scores"]["score3"]
            )
            contributions = {
                term: weight * (winner["measured_terms"][term] - baseline["measured_terms"][term])
                for term, weight in weights.items()
                if term != "ss_pair"
            }
            # The shared core ledger has no stage-dependent ss_pair column.
            contributions["ss_pair"] = score_difference - sum(contributions.values())
            output.append(
                {
                    "selected": name,
                    "best_archived_tm": oracle,
                    "weighted_term_differences": contributions,
                    "score_difference": score_difference,
                    "selected_agreement": winner["experimental_agreement"],
                    "best_archived_tm_agreement": baseline["experimental_agreement"],
                }
            )
        result[arm] = output
    return result


def main():
    protocol_path = WORK / "protocol.json"
    if digest(protocol_path) != PROTOCOL_SHA256 or mdtraj.__version__ != "1.11.2":
        raise ValueError("Unexpected protocol or DSSP implementation")
    protocol = json.loads(protocol_path.read_text())
    resources = protocol["resources"]
    stock_path = OUT / "stock-energy-audit.json"
    if (
        digest(stock_path) != resources["stock_ledger"]
        or STAGE_WEIGHT_HASHES != resources["weight_files"]
    ):
        raise ValueError("Unexpected baseline or stage weights")
    stock = json.loads(stock_path.read_text())["targets"]
    geometry = load_centroid_geometry(
        WORK / "centroid-geometry-manifest.json", expected_sha256=resources["geometry"]
    )
    inputs = load_fixed_score_inputs()
    targets = {}
    for target, (path, mask, role) in SOURCE.items():
        if resources["reference"][target] != {
            "sha256": digest(path),
            "residues": list(mask),
            "role": role,
        }:
            raise ValueError(f"Changed reference or mask for {target}")
        sequence, xyz = read_backbone(path, mask)
        stock_rows = {row["name"]: row for row in stock[target]["rows"]}
        fixed = candidates(
            target, sequence, xyz, geometry, resources["archive_decoys"][target], stock_rows
        )
        rows = score_rows(fixed, sequence, geometry, xyz[:, 1], inputs)
        rankings = {stage: ranking(rows, ARMS, stage) for stage in STAGE_WEIGHT_HASHES}
        archive_names = resources["archive_decoys"][target]
        stock_winner = min(archive_names, key=lambda name: stock_rows[name]["score"]["total"])
        targets[target] = {
            "role": role,
            "archive_count": len(fixed) - 4,
            "rows": rows,
            "rankings": rankings,
            "score3_selected_vs_highest_input_tm": stage4_comparison(
                rows, rankings["score3"], inputs["weights"]["score3"]
            ),
            "stock_archive_winner": {
                "name": stock_winner,
                "tm_on_frozen_input": rows[stock_winner]["arms"]["cartesian"][
                    "experimental_agreement"
                ]["tm_score"],
            },
        }
    write_json(
        WORK / "score-and-rank-audit.json", {"protocol_sha256": PROTOCOL_SHA256, "targets": targets}
    )


if __name__ == "__main__":
    main()
