"""Summarize saved student gains, with the gate-minus-dual score paired by seed."""

import hashlib
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from . import score
from .score import Float, Record

CHANNELS = ("annotations", "STRING", "physical")
Mask = NDArray[np.bool_]
AVAILABILITY = "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9"


def read_pair(
    root: Path, seed: int, names: list[str], truth: Float
) -> tuple[Float, Float, Record, Float]:
    metrics = {}
    runs = []
    hashes = {}
    weights = np.zeros((261, 2))
    gains = np.empty((0, 3))
    for arm in ("dual", "gate"):
        m, raw = score.read_fit(root / f"results/{arm}_{seed}", arm)
        hashes[arm] = m["hashes"]
        metrics[arm] = score.audit(m, seed)
        runs.append(score.pearson(raw, names, truth))
        if arm == "gate":
            with np.load(io.BytesIO(raw)) as z:
                gains = np.concatenate(
                    [z["gain_" + x] for x in ("fit", "tune", "hold")]
                ).astype(np.float64)
                weights = z["gate_weight"]
                assert weights.shape == (261, 2) and np.isfinite(weights).all()
    assert metrics["dual"] == metrics["gate"]
    return np.stack(runs), gains, hashes, weights.astype(np.float64)


def availability(root: Path, ok: Mask) -> Mask:
    raw = score.verify(
        root.parent / "stringmask-1221-2206/availability.npz", AVAILABILITY
    )
    with np.load(io.BytesIO(raw)) as src:
        have = np.column_stack(
            [np.ones(2057, dtype=bool), src["string"], src["physical"]]
        )
    np.testing.assert_array_equal(have[1703:, 1], ok)
    assert tuple(have.sum(0)) == (2057, 1882, 2050)
    return have


def correlation(x: Float, y: Float) -> float | None:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def gains_by_channel(g: Float, seeds: list[int]) -> Record:
    by_channel = {}
    for k, key in enumerate(CHANNELS):
        x = g[:, :, k]
        by_channel[key] = dict(
            mean=float(x.mean()),
            std=float(x.std()),
            mean_by_seed=x.mean(1).tolist(),
            quantiles=np.quantile(x, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
            across_gene_sd_of_mean=float(x.mean(0).std()),
            pairwise_pearson={
                f"{seeds[i]}_{seeds[j]}": correlation(x[i], x[j])
                for i, j in combinations(range(len(seeds)), 2)
            },
            above_one=int((x.mean(0) > 1).sum()),
        )
    return dict(
        n=g.shape[1],
        channels=by_channel,
        mean_gain_ratio_string_to_physical=float((g[:, :, 1] / g[:, :, 2]).mean())
        if (g[:, :, 2] > 0).all()
        else None,
        physical_above_string=int((g.mean(0)[:, 2] > g.mean(0)[:, 1]).sum()),
        annotations_largest=int((g.mean(0).argmax(1) == 0).sum()),
        both_ppi_below_one=int((g.mean(0)[:, 1:] < 1).all(1).sum()),
    )


def compare(v: Float, g: Float, hold: bool) -> Record:
    d = v[:, 1] - v[:, 0]
    delta = d.mean(0)
    out: Record = dict(
        n=len(delta),
        dual=float(v[:, 0].mean()),
        gate=float(v[:, 1].mean()),
        delta=float(delta.mean()),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
        win_every_seed=int((d > 0).all(0).sum()),
        loss_every_seed=int((d < 0).all(0).sum()),
        median_delta=float(np.median(delta)),
        mean_winning_delta=float(delta[delta > 0].mean())
        if (delta > 0).any()
        else None,
        mean_losing_delta=float(delta[delta < 0].mean()) if (delta < 0).any() else None,
        by_seed=d.mean(1).tolist(),
        wins_by_seed=(d > 0).sum(1).tolist(),
        gain_delta_pearson={
            key: correlation(g.mean(0)[:, i], delta) for i, key in enumerate(CHANNELS)
        },
    )
    if hold:
        out["contribution_to_hold"] = float(delta.sum() / 272)
    return out


def genes(names: list[str], scores: Float, gains: Float, ok: Mask) -> dict[str, Record]:
    detail = {}
    for j, name in enumerate(names):
        x = scores[:, :, j]
        g = gains[:, j]
        detail[name] = dict(
            split="tune" if j < 82 else "hold",
            string_covered=bool(ok[j]),
            eight=name in score.EIGHT,
            dual=float(x[:, 0].mean()),
            gate=float(x[:, 1].mean()),
            delta=float((x[:, 1] - x[:, 0]).mean()),
            by_seed_delta=(x[:, 1] - x[:, 0]).tolist(),
            mean_gain=g.mean(0).tolist(),
            by_seed_gain=g.tolist(),
        )
    return detail


DUAL = "42a6f6a6a91d4dc6019d4def356f801e3fe95cefe94b40edd367d8f5680651e0"


def source_inputs(root: Path, available: Mask) -> Float:
    path = root.parent / "stringmask-1221-2206/dual.pt"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DUAL
    mat = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[
        "identity"
    ].numpy()
    assert mat.shape == (2057, 224)
    norms = np.linalg.norm(mat.reshape(2057, 2, 112), axis=2)
    np.testing.assert_array_equal(norms > 0, available[:, 1:])
    return np.column_stack([np.log1p(norms), available[:, 1:], np.ones(2057)])


def log_odds(g: Float, meta: Float, w: Float) -> Record:
    """Recover the annotation-dependent term by subtracting the measured inputs.

    The two log odds relative to annotation equal twice the log gain ratios.
    The three terms shown add in logit space. They describe the gate alone.
    """
    projections = meta[:, :2] @ w[:, 256:258]
    offset = meta[:, 2:] @ w[:, 258:]
    out: Record = {}
    for j, name in enumerate(CHANNELS[1:]):
        if (g[:, :, j + 1] == 0).all():
            continue
        assert (g[:, :, j + 1] > 0).all()
        raw = 2 * np.log(g[:, :, j + 1] / g[:, :, 0])
        norm = projections[:, :, j]
        bias = offset[:, :, j]
        anno = raw - norm - bias
        out[name] = dict(
            bias_minus_own_availability=(w[:, 260, j] - w[:, 258 + j, j]).tolist(),
            total=float(raw.mean()),
            norm_term=float(norm.mean()),
            availability_and_bias=float(bias.mean()),
            annotation_term=float(anno.mean()),
            sd_total=float(raw.std()),
            sd_norm=float(norm.std()),
            sd_annotation=float(anno.std()),
            norm_correlation=correlation(raw.ravel(), norm.ravel()),
            own_norm_vs_gain=correlation(meta[:, j], g[:, :, j + 1].mean(0)),
            mean_norm_coefficients=w[:, 256:258, j].mean(0).tolist(),
            mean_coverage_and_bias_coefficients=w[:, 258:, j].mean(0).tolist(),
        )
    return out


def main(root: Path) -> None:
    if not __debug__:
        raise RuntimeError("Assertions required")
    names, truth, ok, _ = score.references(root.parent)
    seeds = [
        i
        for i in score.Seeds
        if all(
            (root / f"results/{arm}_{i}/verified").exists() for arm in ("gate", "dual")
        )
    ]
    assert len(seeds) >= 2
    available = availability(root, ok)
    v, g, hashes, ws = zip(
        *(read_pair(root, i, names, truth) for i in seeds), strict=True
    )
    scores = np.stack(v)
    gains = np.stack(g)
    assert np.isfinite(gains).all() and (gains >= 0).all()
    for a in gains:
        np.testing.assert_array_equal(a > 0, available)
        np.testing.assert_allclose((a * a).sum(1), available.sum(1), rtol=1e-6)
    fit = np.arange(2057) < 1703
    hold = np.arange(2057) >= 1785
    both = available[:, 1:].all(1)
    physical_only = ~available[:, 1] & available[:, 2]
    sets = {
        "all_both": both,
        "fit_both": fit & both,
        "hold_both": hold & both,
        "tune_both": ~hold & ~fit & both,
        "physical_only": physical_only,
        "fit_physical_only": fit & physical_only,
        "hold_physical_only": hold & physical_only,
    }
    split = hold[1703:]
    eight = np.isin(names, score.EIGHT)
    groups = {
        "hold_all": split,
        "hold_missing": split & ~ok,
        "hold_covered": split & ok,
        "hold_eight": eight,
        "hold_other": split & ~eight,
        "hold_covered_other": split & ok & ~eight,
        "tune_all": ~split,
        "tune_missing": ~split & ~ok,
        "tune_covered": ~split & ok,
        "pooled_missing": ~ok,
    }
    per_gene = genes(names, scores, gains[:, 1703:], ok)
    ordered = sorted(names[82:], key=lambda name: per_gene[name]["delta"])
    metadata = source_inputs(root, available)
    report = dict(
        source_hash=DUAL,
        log_odds={
            name: log_odds(gains[:, ix], metadata[ix], np.stack(ws))
            for name, ix in sets.items()
        },
        seeds=seeds,
        finished=len(seeds) == 3,
        hashes=hashes,
        channels=CHANNELS,
        quantiles=[0, 0.05, 0.25, 0.5, 0.75, 0.95, 1],
        reference_availability=AVAILABILITY,
        distribution={
            name: gains_by_channel(gains[:, ix], seeds) for name, ix in sets.items()
        },
        comparisons={
            name: compare(
                scores[:, :, ix], gains[:, 1703:][:, ix], name.startswith("hold_")
            )
            for name, ix in groups.items()
        },
        missing=[name for i, name in enumerate(names) if not ok[i]],
        top_four_loss_contribution_to_hold=sum(
            per_gene[name]["delta"] for name in ordered[:4]
        )
        / 272,
        remaining_268_contribution_to_hold=sum(
            per_gene[name]["delta"] for name in ordered[4:]
        )
        / 272,
        largest_losses=ordered[:10],
        largest_gains=ordered[:-11:-1],
        per_gene=per_gene,
    )
    path = Path(
        "gain-report.json" if len(seeds) == 3 else f"gain-report-{len(seeds)}.json"
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)
    print(json.dumps(report["comparisons"], indent=1))
    print(json.dumps(report["distribution"]["hold_both"], indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
