"""Lean-backed score, budget and paired metrics."""

from fractions import Fraction
from pathlib import Path

from viper.metrics import metric
from viper.specifications import RationalSpec

LEAN = Path(__file__).resolve().parents[1] / "lean"
RATE = RationalSpec(
    LEAN,
    "Neighborhood",
    "Neighborhood.fraction",
    ("hits", "total"),
    "2f3f1ddfaec9ced7a41740a6aae603791cd9225b3d97d2f0fef1c5fdc6df049d",
)
DELTA = RationalSpec(
    LEAN,
    "Neighborhood",
    "Neighborhood.difference",
    ("treated", "control"),
    "949f982fc1ab2837916c7e73da1325f6f3976796f1a6c2cd040d3b87416181f4",
)
CAP = RationalSpec(
    LEAN,
    "Neighborhood",
    "Neighborhood.slack",
    ("reference", "first", "second"),
    "cc7afe6731e51f2f739e35f13d19e6ad0c5e183d05be5933c6e9aa8c2a242847",
)


@metric(specification=RATE)
def attenuation_rate(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total


@metric(specification=RATE)
def suppression_rate(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total


@metric(specification=RATE)
def mean_pearson(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total


@metric(
    specification=DELTA,
    requires={"treated": (mean_pearson, "value"), "control": (mean_pearson, "value")},
)
def paired_change(treated: Fraction, control: Fraction) -> Fraction:
    return treated - control


@metric(specification=CAP)
def gradient_slack(reference: Fraction, first: Fraction, second: Fraction) -> Fraction:
    return reference - 4 * (first + second)


@metric(specification=RATE)
def winning_fraction(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total


@metric(specification=RATE)
def norm_bound(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total


@metric(specification=RATE)
def clock_agreement(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total


@metric(specification=RATE)
def donor_summary(hits: Fraction, total: Fraction) -> Fraction:
    return hits / total
