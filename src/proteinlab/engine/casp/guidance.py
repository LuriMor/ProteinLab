"""Extract sparse distance observations from an exact-sequence AI reference."""

import numpy as np

from proteinlab.engine.casp.anchor_fit import SeededAnchors, project_backbone_anchors
from proteinlab.engine.casp.energy import DistanceRestraint
from proteinlab.engine.geometry import BACKBONE_ATOMS
from proteinlab.engine.reference_structure import ReferenceStructure

GUIDE_POLICY = "ai-target-distance-guidance-v1"
ANCHOR_GUIDE_POLICY = "ai-target-masked-anchor-guidance-v1"


def target_distances(
    sequence: str,
    reference: ReferenceStructure,
) -> tuple[DistanceRestraint, ...]:
    """Use only high-confidence, nonlocal Cα contacts from the target prediction.

    PAE indicates relative placement uncertainty when supplied. pLDDT is used
    as a site filter and is not interpreted as pair confidence.
    """
    if reference.sequence != sequence:
        raise ValueError("Guidance requires the exact query sequence")
    if reference.ca_plddt is None:
        return ()
    ca = np.asarray(reference.ca_coordinates)
    confidence = np.asarray(reference.ca_plddt)
    pae = None if reference.pae_angstrom is None else np.asarray(reference.pae_angstrom)
    i, j = np.triu_indices(len(sequence), k=6)
    distance = np.linalg.norm(ca[i] - ca[j], axis=1)
    eligible = (confidence[i] >= 70) & (confidence[j] >= 70) & (distance <= 8.0)
    if pae is not None:
        error = np.maximum(pae[i, j], pae[j, i])
        eligible &= error <= 5.0
    # Use a fixed soft scale for providers without PAE. PAE widens the penalty
    # conservatively, without claiming it is a calibrated Gaussian deviation.
    scale = np.full(len(i), 2.0) if pae is None else np.maximum(2.0, error)
    ranked = np.lexsort((i, j, distance, scale, -np.minimum(confidence[i], confidence[j])))
    pairs = ranked[eligible[ranked]][: len(sequence)]
    return tuple(
        DistanceRestraint(int(i[k]), int(j[k]), float(distance[k]), float(scale[k])) for k in pairs
    )


def target_anchors(sequence: str, reference: ReferenceStructure) -> SeededAnchors | None:
    """Anchor one sufficiently complete high-confidence region of an exact reference."""
    if reference.sequence != sequence:
        raise ValueError("Guidance requires the exact query sequence")
    if reference.ca_plddt is None:
        return None
    high = np.flatnonzero(np.asarray(reference.ca_plddt) >= 70)
    if reference.pae_angstrom is not None and len(high):
        pae = np.asarray(reference.pae_angstrom)
        good = np.maximum(pae, pae.T)[high[:, None], high] <= 5.0
        # Pick a reproducible mutually consistent group without joining uncertain domains.
        clusters = []
        order = np.argsort(-good.sum(axis=1), kind="stable")
        for first in order:
            cluster = [first]
            for candidate in order:
                if candidate != first and np.all(good[candidate, cluster]):
                    cluster.append(candidate)
            clusters.append(cluster)
        high = np.sort(high[max(clusters, key=len)])
    if len(high) < max(8, 0.65 * len(sequence)):
        return None
    by_site = {(atom.residue_index, atom.atom_name): atom.xyz_angstrom for atom in reference.atoms}
    try:
        xyz = np.array(
            [[by_site[i, name] for name in BACKBONE_ATOMS] for i in range(1, len(sequence) + 1)]
        )
    except KeyError:
        return None
    return project_backbone_anchors(sequence, xyz, tuple((int(i), int(i)) for i in high))
