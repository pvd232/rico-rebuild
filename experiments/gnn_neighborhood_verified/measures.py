"""Lean-checked scalar functions and the ordered FIT bank measurement."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from viper.config import DiagnosticConfig
from viper.metrics import metric
from viper.specifications import RationalSpec
from viper.stages import StageContext, diagnostic

LEAN = Path(__file__).resolve().parent / "lean"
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
def neighbor_agreement(hits: Fraction, total: Fraction) -> Fraction:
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


def count(raw: bytes) -> int:
    bank = json.loads(raw)
    if set(bank) != {"targets", "proposed"} or len(bank["targets"]) != 1703:
        raise ValueError("wrong bank")
    hits = 0
    for i, (truth, pred) in enumerate(
        zip(bank["targets"], bank["proposed"], strict=True)
    ):
        for row, width in ((truth, 96), (pred, 16)):
            if (
                len(row) != width
                or len(set(row)) != width
                or i in row
                or any(type(j) is not int or not 0 <= j < 1703 for j in row)
            ):
                raise ValueError("invalid FIT list")
        hits += len(set(pred).intersection(truth))
    return hits


@diagnostic(config=DiagnosticConfig)
def audit_fit(context: StageContext[DiagnosticConfig]) -> None:
    raw = context.input_file("bank").read_bytes()
    hits = count(raw)
    measured = context.evaluate(
        neighbor_agreement, hits, 1703 * 16, require_certified=True
    )
    if measured.exact("value") != Fraction(hits, 1703 * 16):
        raise ValueError("inconsistent rate")
    context.outputs["receipt"].write_text(
        json.dumps(
            dict(
                bank=hashlib.sha256(raw).hexdigest(),
                hits=hits,
                slots=1703 * 16,
                result=measured.ref.digest,
                exact=str(measured.exact("value")),
                proof=RATE.sha256,
            )
        )
    )
