"""The weighted composite loss optimized by the response/program predictor."""
import math
from viper.config import MetricConfig
from viper.metrics import MetricContext, metric


@metric(metric_id='shared_program_objective', mode='stateless')
def shared_program_objective(context: MetricContext[MetricConfig], terms: dict[str, float]) -> float:
    expected={'coefficient','gene_correlation','metric_regularization','alignment','reconstruction'}
    if set(terms) != expected or not all(math.isfinite(value) for value in terms.values()):
        raise ValueError('Expected the five finite, weighted objective components')
    return sum(terms.values())
