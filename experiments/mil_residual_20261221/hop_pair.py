"""Train paired Hopfield models and replay their TUNE policy before HOLD.

Both arms use identical asymmetric donor embeddings, teacher and values as
inputs to training. Each neural encoder is fitted independently. The only
query intervention precedes calibration of the KL and MSE weights.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rico.domain.hopfield.asymmetric.retrieval import calibrated_weights
from rico.domain.hopfield.asymmetric.training import (
    calibrate_loss,
    fit_encoder,
    similarity,
)
from rico.domain.hopfield.model import HopfieldEncoder
from rico.stages.hopfield.config import HopfieldTrainConfig

from .score_joint import digest, pearson, read
from .temperature import freeze

SEEDS = (123457, 123458, 123459)
ARMS = ("response", "control")


def load(path: Path) -> dict[str, Any]:
    return torch.load(path, weights_only=True, map_location="cuda")


def inputs(arm: str) -> tuple[dict, dict, torch.Tensor, torch.Tensor]:
    """Check the perturbation key order before replacing any coordinates."""
    src = Path("work/sensitivity/R1_100")
    fit = load(src / "fit_data.pt")
    queries = load(src / "queries.pt")
    patch = load(Path("control.pt"))
    response = load(Path("response.pt"))
    for split, idx in zip(
        ("fit", "tune", "hold"),
        (slice(0, 1703), slice(1703, 1785), slice(1785, None)),
        strict=True,
    ):
        assert patch["perturbations"][split] == queries["ids_" + split]
        d = fit if split == "fit" else queries
        key = "family_" + split
        torch.testing.assert_close(d[key], response["family"][idx])
        if arm == "control":
            d[key] = patch["family"][idx].clone()
        if split != "fit":
            assert torch.count_nonzero(queries["shift_" + split]) == 0
    return (
        fit,
        queries,
        load(src / "keys.pt")["key"],
        load(src / "teacher.pt")["reference"],
    )


def train(arm: str, seed: int, workspace: Path) -> None:
    """Calibrate using the fixed calibration seed, then optimize a seeded model."""
    folder = Path("hop") / f"{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    fit, q, key, teacher = inputs(arm)
    cfg = HopfieldTrainConfig(seed=seed, training_temperature=0.075)
    target = np.load(workspace / "M/tune_truth.npz")
    np.testing.assert_array_equal(target["perts"], q["ids_tune"])
    w, norms = calibrate_loss(fit, key, teacher, cfg)
    checkpoint, _, pred, history = fit_encoder(
        fit,
        key,
        teacher,
        w,
        q,
        torch.as_tensor(target["historical"], device="cuda"),
        cfg,
    )
    torch.save(checkpoint, folder / "model.pt")
    np.save(folder / "tune.npy", pred.numpy())
    freeze(
        str(folder / "selection"),
        dict(
            policy=checkpoint["policy"],
            history=history,
            weights=w.model_dump(),
            norms=norms,
            seed=seed,
            model=digest(folder / "model.pt"),
        ),
    )


@torch.no_grad()
def score(workspace: Path, split: str) -> None:
    """Evaluate each seed on its own. Pair rows by perturbation label."""
    src = Path("work/sensitivity/R1_100")
    records = {
        "inputs": {
            n: digest(src / f"{n}.pt")
            for n in ["fit_data", "queries", "keys", "teacher"]
        },
        "control": digest(Path("control.pt")),
        "script": digest(Path(__file__)),
        "models": {},
    }
    for arm in ARMS:
        for s in SEEDS:
            folder = Path("hop") / f"{arm}_{s}"
            item = read(folder / "selection.json")
            assert item["seed"] == s and item["model"] == digest(folder / "model.pt")
            assert item["policy"]["tune_PD"] == max(
                x["tune_PD"] for x in item["history"]
            )
            records["models"][folder.name] = {
                k: v for k, v in item.items() if k != "history"
            }
    if split == "hold":
        assert read(Path("hop_lock.json")) == records
    target = np.load(
        workspace / ("M/tune_truth.npz" if split == "tune" else "M/benchmark_truth.npz")
    )
    rows = (
        np.arange(82)
        if split == "tune"
        else np.load(workspace / "M/benchmark_split.npz")["rows"]
    )
    assert len(set(rows)) == len(rows) == (82 if split == "tune" else 272)
    scores = {"perts": target["perts"]}
    for arm in ARMS:
        fit, q, key, _ = inputs(arm)
        np.testing.assert_array_equal(
            np.asarray(q["ids_" + split])[rows], target["perts"]
        )
        for s in SEEDS:
            folder = Path("hop") / f"{arm}_{s}"
            ck = load(folder / "model.pt")
            assert ck["policy"] == records["models"][folder.name]["policy"]
            model = HopfieldEncoder(192, ck["hidden_dim"], ck["latent_dim"]).cuda()
            model.load_state_dict(ck["state_dict"])
            sim = similarity(model, q["family_" + split], key)
            pred = (
                (
                    calibrated_weights(sim, ck["policy"]) @ fit["values"]
                    + q["shift_" + split]
                )[rows]
                .cpu()
                .numpy()
            )
            scores[folder.name] = pearson(pred, target["historical"])
            if split == "tune":
                np.testing.assert_allclose(
                    pred, np.load(folder / "tune.npy"), rtol=1e-5, atol=1e-6
                )
                assert abs(scores[folder.name].mean() - ck["policy"]["tune_PD"]) < 1e-6
            print(split, folder.name, scores[folder.name].mean())
    np.savez("hop_" + split + ".npz", **scores)
    if split == "tune":
        freeze("hop_lock", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("mode", choices=["train", "tune", "hold"])
    parser.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.mode == "train":
        for name in ARMS:
            train(name, args.seed, args.workspace)
    else:
        score(args.workspace, args.mode)
