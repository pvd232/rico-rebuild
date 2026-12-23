"""Measure the contribution of graph injection to G predictions."""

from fractions import Fraction

from viper.metrics import metric

from experiments.gnn_neighborhood_verified.measures import RATE
from experiments.gnn_neighborhood_verified.witness import RATE


@metric(specification=RATE)
def mean_graph_contribution(
    hits: Fraction,
    total: Fraction,
) -> Fraction:
    """Compute the mean signed graph contribution across perturbations."""
    return hits / total