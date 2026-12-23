"""Exact binary32 centered products, with signed integer Pearson witnesses."""

import hashlib
import json
import math
from fractions import Fraction

import numpy as np
from viper.config import DiagnosticConfig
from viper.stages import StageContext, diagnostic

from experiments.gnn_neighborhood_verified.measures import RATE, mean_pearson

SCALE = 10**12


def units(u: int) -> int:
    e = (u >> 23) & 255
    if e == 255:
        raise ValueError("nonfinite response")
    m = u & 8388607
    a = m if not e else (m + 8388608) << (e - 1)
    return -a if u >> 31 else a


def row_score(x: list[int], y: list[int]) -> int:
    n = len(x)
    c = n * sum(a * b for a, b in zip(x, y, strict=True)) - sum(x) * sum(y)
    d = (n * sum(a * a for a in x) - sum(x) ** 2) * (
        n * sum(b * b for b in y) - sum(y) ** 2
    )
    if d <= 0:
        raise ValueError("constant row")
    return (-1 if c < 0 else 1) * math.isqrt((SCALE * c) ** 2 // d)


def scores(raw: bytes) -> list[int]:
    x, y = np.frombuffer(raw, dtype="<u4").reshape(2, 82, 5000)
    return [
        row_score(list(map(units, a.tolist())), list(map(units, b.tolist())))
        for a, b in zip(x, y, strict=True)
    ]


@diagnostic(config=DiagnosticConfig)
def score_tune(context: StageContext[DiagnosticConfig]) -> None:
    raw = context.input_file("vectors").read_bytes()
    q = scores(raw)
    result = context.evaluate(mean_pearson, sum(q), 82 * SCALE, require_certified=True)
    if result.exact("value") != Fraction(sum(q), 82 * SCALE):
        raise ValueError("wrong mean")
    context.outputs["receipt"].write_text(
        json.dumps(
            dict(
                vectors=hashlib.sha256(raw).hexdigest(),
                total=sum(q),
                count=82,
                scale=SCALE,
                result=result.ref.digest,
                exact=str(result.exact("value")),
                proof=RATE.sha256,
            )
        )
    )
