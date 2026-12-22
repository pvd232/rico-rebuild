"""Metric binding for exact rates and directed bounds on mean norms."""

from fractions import Fraction
from pathlib import Path

from viper.metrics import metric
from viper.specifications import RationalSpec

RATE = RationalSpec(
    root=Path(__file__).resolve().parents[1] / "lean",
    module="Mass",
    definition="Mass.ratio",
    inputs=("numerator", "denominator"),
    sha256="9e402b44e0a2166c91f6ccd7b8e9a96bd413aab36efd89505f5a36fd09ef9d53",
)


@metric(specification=RATE)
def bounded_rate(numerator: Fraction, denominator: Fraction) -> Fraction:
    return numerator / denominator
