"""Explore donor corrections on the four fixed predictors.

Use the joint MIL library and the prepared inputs from weights.py. Run both
TUNE passes before either HOLD pass. All variants share the same forward
pass per seed, with no labels in the correction functions.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import normalize

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights
from rico.domain.hopfield.asymmetric.training import similarity
from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.mil.inputs import (
    PreparedResponseData,
    load_response_data,
    read_manifest,
)

from . import hop_pair, temperature, weights
from .score_joint import digest, pearson, read
from .temperature import freeze

GRID = {
    "mil": (
        "current",
        "agreement1",
        "agreement2",
        "scale_half",
        "scale",
        "shrink_half",
        "shrink",
    ),
    "hop": ("current", "prior_half", "prior", "shrink_half", "shrink"),
}


def tilt(w: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """Change relative mass without adding donors."""
    updated = w * factor
    updated = updated / updated.sum(1, keepdim=True)
    assert (updated >= 0).all() and torch.isfinite(updated).all()
    assert torch.all(updated[w == 0] == 0)
    torch.testing.assert_close(updated.sum(1), torch.ones_like(w[:, 0]))
    return updated


def shrink(
    bank: torch.Tensor, w: torch.Tensor, mean: torch.Tensor, strength: float
) -> torch.Tensor:
    """Approximate local uncertainty using squared weights and centered distances.

    Compute sum_j w_j² ||x_j − m||² without a query × donor × gene array.
    Correct by 1 − sum_j w_j². Retain the original for single-donor queries.
    """
    center = bank.mean(0, keepdim=True)
    x = bank - bank.mean(1, keepdim=True)
    m = mean - mean.mean(1, keepdim=True)
    w2 = w.square()
    h = w2.sum(1, keepdim=True)
    scatter = (
        w2 @ x.square().sum(1, keepdim=True)
        - 2 * ((w2 @ x) * m).sum(1, keepdim=True)
        + h * m.square().sum(1, keepdim=True)
    )
    var = torch.where(h < 1 - 1e-6, scatter.clamp_min(0) / (1 - h).clamp_min(1e-6), 0.0)
    signal = (m - x.mean(0)).square().sum(1, keepdim=True)
    fraction = (strength * var / signal.clamp_min(1e-12)).clamp(0, 1)
    return mean + fraction * (center - mean)


def mil(
    seed: int,
    arm: str,
    split: str,
    rows: np.ndarray,
    rules: tuple[str, ...],
    names: np.ndarray,
    data: PreparedResponseData,
) -> dict:
    """Keep the decoder fixed. Only its off-basis addition varies."""
    assert read(Path("mil_weights.json"))["selected"] == "reliability"
    blocks = {r: [] for r in rules}
    ck = hop_pair.load(Path("results") / f"{arm}_{seed}" / "model.pt")
    q = torch.linalg.qr(ck["dependency"]["basis"].double(), mode="reduced").Q.float()
    projected = data.fit_truth @ q
    reliability = ck["dependency"]["reliability_raw"].clamp_min(0.05)
    del ck

    def capture(
        base: torch.Tensor, w: torch.Tensor, bank: torch.Tensor
    ) -> torch.Tensor:
        w = weights.adjust(w, reliability, "reliability")
        a = base @ q
        c = w @ projected
        match = normalize(a, dim=1) @ normalize(projected, dim=1).T
        gain = (
            (a * c).sum(1, keepdim=True)
            / c.square().sum(1, keepdim=True).clamp_min(1e-12)
        ).clamp(0.5, 2.0)
        residual = w @ bank
        for rule in rules:
            y = residual
            if rule.startswith("scale"):
                y = y * gain.pow(0.5 if rule.endswith("half") else 1.0)
            elif rule.startswith("agreement"):
                y = tilt(w, torch.exp(float(rule[-1]) * match)) @ bank
            elif rule.startswith("shrink"):
                y = shrink(bank, w, residual, 0.5 if rule.endswith("half") else 1.0)
            blocks[rule].append(base + 0.75 * y)
        return blocks["current"][-1]

    with patch.object(weights, "recover", capture):
        weights.mil_predictions(seed, arm, split, rows, ("original",), names, data)
    assert len(blocks["current"]) == (len(rows) + 127) // 128
    result = {r: torch.cat(v).cpu().numpy() for r, v in blocks.items()}
    return result


def hop(
    seed: int,
    arm: str,
    split: str,
    rows: np.ndarray,
    rules: tuple[str, ...],
    names: np.ndarray,
    diagnostics: dict,
) -> dict:
    """Compare teacher and encoder marginal probabilities on self-masked FIT."""
    fit, queries, key, teacher = hop_pair.inputs(arm)
    np.testing.assert_array_equal(np.asarray(queries["ids_" + split])[rows], names)
    path = Path("hop") / f"{arm}_{seed}" / "model.pt"
    assert (
        digest(path) == read(Path("hop_lock.json"))["models"][path.parent.name]["model"]
    )
    ck = hop_pair.load(path)
    model = HopfieldEncoder(192, ck["hidden_dim"], ck["latent_dim"]).cuda()
    model.load_state_dict(ck["state_dict"])
    sim = similarity(model, fit["family_fit"], key).fill_diagonal_(-torch.inf)
    predicted = calibrated_weights(sim, ck["policy"])
    for matrix in (teacher, predicted):
        assert matrix.shape == (1703, 1703) and matrix.diagonal().count_nonzero() == 0
        assert (matrix >= 0).all()
        torch.testing.assert_close(matrix.sum(1), torch.ones_like(matrix[:, 0]))
    empirical = teacher.mean(0)
    floor = 0.1 / len(empirical)
    ratio = ((empirical + floor) / (predicted.mean(0) + floor)).clamp(0.25, 4.0)
    diagnostics[path.parent.name] = [
        float((tilt(predicted, ratio.pow(p)).mean(0) - empirical).abs().sum() / 2)
        for p in (0.0, 0.5, 1.0)
    ]
    raw = calibrated_weights(
        similarity(model, queries["family_" + split], key), ck["policy"]
    )
    bank = fit["values"]
    scale = bank.std(1, unbiased=False)
    w = weights.adjust(raw, scale.median() / scale.clamp_min(1e-8), "sqrt_rms")
    reference = w @ bank
    outputs = {}
    for rule in rules:
        y = reference
        if rule.startswith("prior"):
            y = tilt(w, ratio.pow(0.5 if rule.endswith("half") else 1.0)) @ bank
        elif rule.startswith("shrink"):
            y = shrink(bank, w, reference, 0.5 if rule.endswith("half") else 1.0)
        outputs[rule] = (y + queries["shift_" + split])[rows].cpu().numpy()
    return outputs


def fingerprints() -> dict:
    """Bind both TUNE choices to the same scripts and preceding decisions."""
    names = [
        "mil_weights.json",
        "hop_weights.json",
        "hop_lock.json",
        "control_lock.json",
        "temperature_lock.json",
    ]
    paths = [Path(n) for n in names] + [
        Path(__file__),
        Path(weights.__file__),
        Path(hop_pair.__file__),
    ]
    return {p.name: digest(p) for p in paths}


@torch.no_grad()
def run(workspace: Path, arch: str, split: str) -> None:
    is_mil = arch == "mil"
    seeds = temperature.SEEDS if is_mil else hop_pair.SEEDS
    arms = ("joint", "control") if is_mil else hop_pair.ARMS
    rules = GRID[arch]
    hashes = fingerprints()
    if split == "hold":
        for name in GRID:
            assert read(Path(f"next_{name}.json"))["hashes"] == hashes
        rules = tuple(
            dict.fromkeys(["current", read(Path(f"next_{arch}.json"))["selected"]])
        )
    truth = np.load(
        workspace / ("M/tune_truth.npz" if split == "tune" else "M/benchmark_truth.npz")
    )
    rows = (
        np.arange(82)
        if split == "tune"
        else np.load(workspace / "M/benchmark_split.npz")["rows"]
    )
    previous = np.load(f"{arch}_weights_{split}.npz")
    np.testing.assert_array_equal(previous["perts"], truth["perts"])
    source = workspace / "sensitivity/R1_100"
    data = (
        load_response_data(
            source / "response_data.pt", read_manifest(source / "manifest.json")
        )
        if is_mil
        else None
    )
    values = {"perts": truth["perts"]}
    report = {}
    diagnostics = {}
    for arm in arms:
        for seed in seeds:
            common = (seed, arm, split, rows, rules, truth["perts"])
            preds = (
                mil(*common, data) if data is not None else hop(*common, diagnostics)
            )
            for rule, pred in preds.items():
                scores = pearson(pred, truth["historical"])
                if rule == "current":
                    old = "reliability" if is_mil else "sqrt_rms"
                    np.testing.assert_allclose(
                        scores, previous[f"{arm}_{seed}_{old}"], rtol=0, atol=1e-7
                    )
                values[f"{arm}_{seed}_{rule}"] = scores
        report[arm] = {
            k: float(np.mean([values[f"{arm}_{s}_{k}"] for s in seeds])) for k in rules
        }
        print(arch, arm, split, report[arm], flush=True)
    np.savez_compressed(f"next_{arch}_{split}.npz", **values)
    if split == "tune":
        ref = report[arms[0]]
        freeze(
            "next_" + arch,
            dict(
                selected=max(ref, key=ref.__getitem__),
                means=report,
                hashes=hashes,
                fit_tv=diagnostics,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("architecture", choices=GRID)
    parser.add_argument("split", choices=["tune", "hold"])
    args = parser.parse_args()
    run(args.workspace, args.architecture, args.split)
