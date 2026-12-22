"""Audit the spread of the inferred partner profiles and projected coordinates.

Run from the experiment directory. The CPU reproduces the saved RTX run's
projection from its archived 1703 by 112 code matrix. Diagnostics describe
partner probabilities, before the support guard, separately from graph edges.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
Record = dict[str, Any]


def unit(x: Float) -> Float:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20)


def between(x: Float) -> float:
    v = unit(x)
    return float((v @ v.T)[np.triu_indices(len(v), 1)].mean())


def top_four(x: Float) -> Float:
    """Share the remaining slots over the whole tie at the cutoff."""
    cut = np.partition(x, -4, axis=1)[:, -4:]
    t = cut.min(1, keepdims=True)
    above = x > t
    tied = x == t
    slots = 4 - above.sum(1, keepdims=True)
    shares = above + tied * (slots / tied.sum(1, keepdims=True))
    np.testing.assert_allclose(shares.sum(1), 4)
    return shares


def geometry(
    logits: Float, truth: Float, codes: Float, empty: Mask, ids: list[str]
) -> Record:
    d = logits - logits.max(1, keepdims=True)
    prob = np.exp(d)
    prob /= prob.sum(1, keepdims=True)
    effective = 1 / (prob**2).sum(1)
    load = top_four(logits).sum(0)
    leaders = np.argsort(-load)[:4]
    pred = unit(prob)
    actual = unit(truth)
    pz = unit(pred @ codes)
    az = unit(actual @ codes)
    out: Record = dict(
        n=len(pred),
        effective_median=float(np.median(effective)),
        effective_quartiles=np.quantile(effective, [0.25, 0.75]).tolist(),
        median_largest_probability=float(np.median(prob.max(1))),
        total_selections=float(load.sum()),
        top_four_share=float(load[leaders].sum() / load.sum()),
        top_four={ids[i]: float(load[i]) for i in leaders},
        candidates_selected=int((load > 0).sum()),
        raw_empty_selections=float(load[empty].sum()),
        raw_empty_mass=float(prob[:, empty].sum(1).mean()),
        mean_pair_cosine=between(pred),
        mean_pair_projected=between(pz),
    )
    if truth.any(1).all():
        out.update(
            observed_pair_cosine=between(actual),
            observed_pair_projected=between(az),
            average_match=float((pred * actual).sum(1).mean()),
            projected_match=float((pz * az).sum(1).mean()),
            projected_permuted_mean=float(pz.mean(0) @ az.mean(0)),
        )
    return out


def read(path: Path, expected: str) -> bytes:
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == expected
    return b


def main(root: Path, summary: Path) -> None:
    manifest = json.loads(summary.read_bytes())["provenance"]
    pins = root.parent / "stringmask-1221-2206/availability.npz"
    with np.load(io.BytesIO(read(pins, manifest["availability"]))) as av:
        ids = av["ids"].tolist()
        empty = ~av["string"][:1703]
    source = root.parent / "string112-1221-2106/source.npz"
    with np.load(io.BytesIO(read(source, manifest["source"]))) as raw:
        loc = {g: i for i, g in enumerate(raw["hgnc_ids"].tolist())}
        ix = [loc[g] for g in ids]
        truth = raw["E"][np.ix_(ix[1703:], ix[:1703])].astype(np.float64)
    assert int(empty.sum()) == 168
    codes = np.load(
        io.BytesIO(
            read(
                root / "codes.npy",
                "25eccb802a1f4e01a669f142f93285d8444baf8dddf1049b627b9b75828caca4",
            )
        )
    ).astype(np.float64)
    assert codes.shape == (1703, 112)
    degree = (truth > 0).sum(1)
    hold = np.arange(354) >= 82
    masks = dict(
        hold_covered=hold & (degree > 0),
        hold_sparse=hold & (degree > 0) & (degree <= 4),
        hold_missing=hold & (degree == 0),
        tune_missing=(~hold) & (degree == 0),
        all_missing=degree == 0,
        all_queries=degree >= 0,
    )
    out: Record = {}
    for seed in manifest["seeds"]:
        for arm in ("joint", "response"):
            tag = f"{arm}_{seed}"
            fit = manifest["fits"][tag]
            archive = read(root / f"results/{tag}/metrics.tar", fit["metrics"])
            with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
                member = bundle.extractfile("predictions.npz")
                assert member is not None
                b = member.read()
                assert hashlib.sha256(b).hexdigest() == fit["predictions"]
            with np.load(io.BytesIO(b)) as z:
                scores = np.concatenate((z["tune_logits"], z["hold_logits"])).astype(
                    np.float64
                )
            assert scores.shape == (354, 1703) and np.isfinite(scores).all()
            out[tag] = {
                k: geometry(scores[m], truth[m], codes, empty, ids)
                for k, m in masks.items()
            }
            out[tag]["first_batch"] = [
                dict(
                    epoch=g["epoch"],
                    gradient_cosine=g["cosine"],
                    weighted_ratio=(0.05 if arm == "joint" else 0)
                    * g["links"]
                    / g["response"],
                )
                for g in fit["gradients"]
            ]
    Path("geometry.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    main(args.root.resolve(), args.summary)
