"""Evaluate the final donor-weight interventions on frozen individual models.

First run 'tune' for an architecture and then 'hold'. Each TUNE pass
replays the unmodified checkpoint and freezes a single rule on Response64.
HOLD compares only that rule to the unchanged predictions for each identity.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights
from rico.domain.hopfield.asymmetric.training import similarity
from rico.domain.hopfield.model import HopfieldEncoder
from rico.domain.mil import inference
from rico.domain.mil.config import ModelConfig
from rico.domain.mil.inputs import (
    PreparedResponseData,
    load_response_data,
    proxy_geometry,
    read_manifest,
)
from rico.domain.mil.model import construct_model
from rico.domain.mil.serialization import seed_all

from . import hop_pair, temperature
from .score_joint import digest, pearson, read
from .temperature import freeze
from .trial.off_basis import recover

GRID = {
    "mil": ("original", "sqrt_reliability", "reliability", "soft", "sharp"),
    "hop": ("original", "sqrt_rms", "rms"),
}


def adjust(weights: torch.Tensor, measure: torch.Tensor, rule: str) -> torch.Tensor:
    """Tilt the existing probability mass without adding a donor."""
    if rule == "original":
        return weights
    assert weights.shape[1] == measure.numel() == 1703
    if rule in ("soft", "sharp"):
        changed = weights.pow(0.75 if rule == "soft" else 1.25)
    else:
        assert rule in ("sqrt_reliability", "reliability", "sqrt_rms", "rms")
        changed = weights * measure.reshape(1, -1).pow(
            0.5 if rule.startswith("sqrt") else 1.0
        )
    changed = changed / changed.sum(1, keepdim=True)
    assert (changed >= 0).all() and torch.isfinite(changed).all()
    assert (changed[weights == 0] == 0).all()
    torch.testing.assert_close(changed.sum(1), torch.ones_like(changed[:, 0]))
    return changed


def hop_predictions(
    seed: int,
    arm: str,
    split: str,
    rows: np.ndarray,
    rules: tuple[str, ...],
    names: np.ndarray,
) -> dict:
    fit, q, key, _ = hop_pair.inputs(arm)
    np.testing.assert_array_equal(np.asarray(q["ids_" + split])[rows], names)
    path = Path("hop") / f"{arm}_{seed}" / "model.pt"
    assert (
        digest(path) == read(Path("hop_lock.json"))["models"][path.parent.name]["model"]
    )
    ck = hop_pair.load(path)
    model = HopfieldEncoder(192, ck["hidden_dim"], ck["latent_dim"]).cuda()
    model.load_state_dict(ck["state_dict"])
    w = calibrated_weights(similarity(model, q["family_" + split], key), ck["policy"])
    v = fit["values"]
    rms = v.std(1, unbiased=False)
    factor = rms.median() / rms.clamp_min(1e-8)
    return {
        k: (adjust(w, factor, k) @ v + q["shift_" + split])[rows].cpu().numpy()
        for k in rules
    }


def mil_predictions(
    seed: int,
    arm: str,
    split: str,
    rows: np.ndarray,
    rules: tuple[str, ...],
    names: np.ndarray,
    data: PreparedResponseData | None,
) -> dict:
    """Capture the original decoder output and masked weights in one forward pass."""
    assert data is not None
    np.testing.assert_array_equal(np.asarray(data.perturbations[split])[rows], names)
    path = Path("results") / f"{arm}_{seed}" / "model.pt"
    lock = read(
        Path("temperature_lock.json" if arm == "joint" else "control_lock.json")
    )
    assert digest(path) == lock["records"][str(seed)]["sha256"]
    ck = hop_pair.load(path)
    state = ck["dependency"]
    data.identity[:, :64] = state["family"]
    data.prepared_proxy_geometry = proxy_geometry(data.episodes, data.split_rows, state)
    seed_all(seed)
    env = data.environment(state)
    model, _ = construct_model(
        data,
        env,
        seed,
        ck["program_rank"],
        ck["propagation_depth"],
        ModelConfig(**ck["architecture"]),
    )
    model.load_state_dict(ck["model"])
    reliability = state["reliability_raw"].clamp_min(0.05)
    batches = {k: [] for k in rules}

    def capture(
        prediction: torch.Tensor, weights: torch.Tensor, bank: torch.Tensor
    ) -> torch.Tensor:
        for k in rules:
            batches[k].append(
                recover(prediction, adjust(weights, reliability, k), bank)
            )
        return batches["original"][-1]

    assert (
        inference.TEMPERATURE_MULTIPLIER
        == read(Path("temperature_lock.json"))["chosen"]
    )
    with patch.object(inference, "recover", capture):
        inference.predict_split(model, env, split, torch.as_tensor(rows, device="cuda"))
    return {k: torch.cat(parts).cpu().numpy() for k, parts in batches.items()}


@torch.no_grad()
def run(workspace: Path, arch: str, split: str) -> None:
    mil = arch == "mil"
    seeds = temperature.SEEDS if mil else hop_pair.SEEDS
    arms = ("joint", "control") if mil else hop_pair.ARMS
    name = arch + "_weights"
    hashes = {
        p: digest(Path(p))
        for p in (
            ["temperature_lock.json", "control_lock.json"] if mil else ["hop_lock.json"]
        )
    }
    hashes["code"] = digest(Path(__file__))
    rules = GRID[arch]
    if split == "hold":
        lock = read(Path(name + ".json"))
        assert lock["hashes"] == hashes
        rules = tuple(dict.fromkeys(["original", lock["selected"]]))
    t = np.load(
        workspace / ("M/tune_truth.npz" if split == "tune" else "M/benchmark_truth.npz")
    )
    rows = (
        np.arange(82)
        if split == "tune"
        else np.load(workspace / "M/benchmark_split.npz")["rows"]
    )
    scores = {"perts": t["perts"]}
    data = None
    if mil:
        src = workspace / "sensitivity/R1_100"
        data = load_response_data(
            src / "response_data.pt", read_manifest(src / "manifest.json")
        )
    means = {}
    for arm in arms:
        ref = np.load(f"{arm if mil else 'hop'}_{split}.npz")
        np.testing.assert_array_equal(ref["perts"], t["perts"])
        for seed in seeds:
            args = (seed, arm, split, rows, rules, t["perts"])
            predictions = (
                mil_predictions(*args, data) if mil else hop_predictions(*args)
            )
            for k, pred in predictions.items():
                score = pearson(pred, t["historical"])
                if k == "original":
                    baseline = ref[f"{seed}_0.975" if mil else f"{arm}_{seed}"]
                    np.testing.assert_allclose(score, baseline, atol=1e-7, rtol=0)
                scores[f"{arm}_{seed}_{k}"] = score
        means[arm] = {
            k: float(np.mean([scores[f"{arm}_{s}_{k}"] for s in seeds])) for k in rules
        }
        print(arm, split, means[arm])
    np.savez(name + "_" + split + ".npz", **scores)
    if split == "tune":
        first = means[arms[0]]
        freeze(
            name,
            dict(hashes=hashes, tune=means, selected=max(first, key=first.__getitem__)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("architecture", choices=GRID)
    parser.add_argument("split", choices=["tune", "hold"])
    args = parser.parse_args()
    run(args.workspace, args.architecture, args.split)
