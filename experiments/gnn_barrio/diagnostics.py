"""Measure the contribution of graph injection to G predictions."""

from fractions import Fraction

from viper.metrics import metric

from experiments.gnn_neighborhood_verified.measures import RATE
from experiments.gnn_neighborhood_verified.witness import SCALE, scores


@metric(specification=RATE)
def mean_graph_contribution(
    hits: Fraction,
    total: Fraction,
) -> Fraction:
    """Compute the mean signed graph contribution across perturbations."""
    return hits / total
    @dataclass(frozen=True)

@dataclass(frozen=True)
class GraphDiagnostics:
    """Paired graph contributions for one trained G checkpoint."""

    perturbations: tuple[str, ...]
    adjusted: tuple[int, ...]
    zero: tuple[int, ...]

    @property
    def contribution(self) -> tuple[int, ...]:
        """Return signed graph contributions in scaled Pearson units."""
        return tuple(
            a - b
            for a, b in zip(self.adjusted, self.zero, strict=True)
        )

    @property
    def improved(self) -> tuple[bool, ...]:
        """Identify perturbations that benefit from graph injection."""
        return tuple(delta > 0 for delta in self.contribution)