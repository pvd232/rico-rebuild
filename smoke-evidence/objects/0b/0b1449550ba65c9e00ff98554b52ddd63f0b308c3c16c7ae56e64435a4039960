"""All public quantities require a compiled VIPER metric."""
from fractions import Fraction
from pathlib import Path
from viper.metrics import metric
from viper.specifications import RationalSpec
from pins import AVERAGE,PAIRED

ROOT=Path(__file__).resolve().parent/'lean'
MEAN=RationalSpec(root=ROOT,module='GraphStudy',definition='GraphStudy.average',
                  inputs=('total','count'),sha256=AVERAGE)
DELTA=RationalSpec(root=ROOT,module='GraphStudy',definition='GraphStudy.paired',
                   inputs=('treated','control','count'),sha256=PAIRED)

@metric(specification=MEAN)
def exact_mean(total: Fraction, count: Fraction) -> Fraction:
    """Average the supplied rational sum over the specified population."""
    return total / count

@metric(specification=DELTA)
def paired_gain(treated: Fraction, control: Fraction, count: Fraction) -> Fraction:
    """Mean paired change on the same ordered panel of observations."""
    return (treated - control) / count
