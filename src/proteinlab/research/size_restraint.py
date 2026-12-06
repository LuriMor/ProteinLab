"""Reference-free pressure against expanded soluble-protein conformations."""

from proteinlab.engine.diagnostics import alpha_carbon_radius_of_gyration
from proteinlab.engine.geometry import BackboneModel


def relative_size_excess(model: BackboneModel) -> float:
    """Measure excess Cα radius above a broad globular-protein size envelope.

    The published length relation is 2.4 Å × N**0.38. The 1.2 multiplier is
    an exploratory allowance for its population scatter and the use of Cα.
    """
    size_limit = 1.2 * 2.4 * len(model.sequence) ** 0.38
    radius = alpha_carbon_radius_of_gyration(model.coordinates[:, 1])
    return max(0.0, radius / size_limit - 1.0)
