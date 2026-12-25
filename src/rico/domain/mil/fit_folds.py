"""Outcome-blind exact outer FIT folds and distinct inner selection sets."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from rico.hashing import ordered_strings_sha256

SEEDS = (123464, 123465, 123466)
WEIGHT = 0.1

FIT_SHA = "d7c30ad80cbe71f82227ebd93b3c4d87e9b91a13106cdf71867e2abc2f2cd98b"
FOLD_HASHES = (
    (
        "fbb49740328fbd0a74b5ce94d4abd42446cc5b1308b93ba9232b4a7a3150ac84",
        "9f32bc8391a3fb357f13415d3500b38bc1b77b86b6792d58ce9632b324f99df3",
        "2727c7e9d4428fc2702af9d31a558ff7dc7025a25b86f739e83d5e49159a085f",
    ),
    (
        "0cebfc5277ed43a17da1853ea7e7eb02d888e71e5e39642782a8ecb403acbd44",
        "02de13c8f48e4beec9163c55287964ff285cb75aac922f02c4897209f2d72713",
        "6283581e037adf986eccbed360b9b34c6701291c20b57d746d1be6128ffc8aab",
    ),
    (
        "52a828d0239cf9c5909d412d48e50efe78e715cba45f74d247e1d9d2337cf81b",
        "e6ac36f961a51e749955d3308af602db03f544874a22896109ab8ae23170d684",
        "6278c37ace41ecc9c39aef61f035f475ac47c32153aabdd043879c368e2b8474",
    ),
)
OUTER_COUNTS = (568, 568, 567)
TUNE_SHA = "7ea7663ce608316434578ae4d3a53959e8518abd831f2f64156c3c6e339e189b"
HOLD_SHA = "b61923b099336dfd1cb161259a6cfa972565b50f70c27b66fa8f0e91114a3eb8"


def validate_fold(
    perts: Mapping[str, Sequence[str]],
    fold: int,
    original_fit: Sequence[str] | None = None,
) -> int:
    if fold not in range(3):
        raise ValueError("Unknown outer FIT fold")
    n = OUTER_COUNTS[fold]
    fit, inner, hold = (perts[k] for k in ("fit", "tune", "hold"))
    full_fit = fit if original_fit is None else original_fit
    kept = set(fit)
    excluded = [p for p in full_fit if p not in kept]
    if (
        tuple(map(len, (full_fit, inner, hold)))
        != (1703 - n - 82, 82, n + 354 + len(excluded))
        or tuple(map(ordered_strings_sha256, (full_fit, inner, hold[:n])))
        != FOLD_HASHES[fold]
        or ordered_strings_sha256(hold[n : n + 82]) != TUNE_SHA
        or ordered_strings_sha256(hold[n + 82 : n + 354]) != HOLD_SHA
        or list(fit) != [p for p in full_fit if p in kept]
        or list(hold[n + 354 :]) != excluded
    ):
        raise ValueError("FIT fold membership differs")
    return n


def fold_partition(old: Mapping[str, Sequence[str]], fold: int) -> dict[str, list[str]]:
    if fold not in range(3) or ordered_strings_sha256(old["fit"]) != FIT_SHA:
        raise ValueError("Original FIT membership differs")
    names = old["fit"]
    ranked = sorted(
        names,
        key=lambda n: hashlib.sha256(("region-fit-fold-v1:" + n).encode()).digest(),
    )
    start = sum(OUTER_COUNTS[:fold])
    outer = set(ranked[start : start + OUTER_COUNTS[fold]])
    inner = set(
        sorted(
            set(names) - outer,
            key=lambda n: hashlib.sha256(
                (f"region-fit-inner-v1:{fold}:" + n).encode()
            ).digest(),
        )[:82]
    )
    result = dict(
        fit=[n for n in names if n not in outer and n not in inner],
        tune=[n for n in names if n in inner],
        hold=[n for n in names if n in outer] + list(old["tune"]) + list(old["hold"]),
    )
    validate_fold(result, fold)
    return result
