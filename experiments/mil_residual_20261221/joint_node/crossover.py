"""Replay a frozen recipient with its own, exchanged or message-free query estimator.

Run once per recipient and seed from its model directory with the fit library
first on PYTHONPATH. The only output is a separate compressed diagnostic file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor


class LinkedStudent(Protocol):
    links: torch.nn.Module
    eval_logits: Tensor


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(folder: Path, condition: str, seed: int, train: str) -> str:
    checks = {
        n: h
        for h, n in (
            line.split() for line in (folder / "ck.sha").read_text().splitlines()
        )
    }
    for name in ("spec.json", "model.pt", "tune_predictions.npz"):
        assert sha(folder / name) == checks[name]
    spec = json.loads((folder / "spec.json").read_text())
    assert spec["joint_condition"] == condition and spec["seed"] == seed
    assert spec["joint_train"] == train
    assert spec["patches"]["joint"] == sha(folder.parent / "arm/joint.py")
    return checks["model.pt"]


def restore(src: ModuleType, folder: Path, seed: int) -> tuple[Any, Any, Any]:
    """Rebuild exactly the model and response environment used by arm.predict."""
    ck = torch.load(folder / "model.pt", map_location="cuda", weights_only=True)
    assert ck["epoch"] == 16 and ck["seed"] == seed
    spec = src.read(folder / "spec.json")
    assert sha(src.SRC / "manifest.json") == spec["manifest"]
    data = src.load_response_data(
        src.SRC / "response_data.pt", src.read_manifest(src.SRC / "manifest.json")
    )
    state = ck["dependency"]
    src.seed_all(seed)
    x, w = src.initialize(src.PRIOR, "mask256", seed)
    start = src.normalize(x @ w)
    torch.testing.assert_close(start, state["family"], rtol=1e-5, atol=1e-6)
    assert data.identity.shape == (2057, 112)
    data.identity = torch.cat(
        (start, torch.zeros_like(data.identity), data.identity), 1
    )
    data.prepared_proxy_geometry = src.proxy_geometry(
        data.episodes, data.split_rows, state
    )
    env = data.environment(state)
    model, _ = src.construct_model(
        data,
        env,
        seed,
        ck["program_rank"],
        ck["propagation_depth"],
        src.ModelConfig(**ck["architecture"]),
    )
    src.raw_fit.attach(model, seed, str(src.PRIOR), "mask256")
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return data, env, model


def heads(model: LinkedStudent, other: Path, seed: int) -> dict[str, Any]:
    """FIT identities come from observed FIT profiles. Only withheld queries call links."""
    donor = torch.load(other / "model.pt", map_location="cpu", weights_only=True)
    assert donor["epoch"] == 16 and donor["seed"] == seed
    cross = copy.deepcopy(model.links)
    cross.load_state_dict(
        {
            key.removeprefix("links."): value
            for key, value in donor["model"].items()
            if key.startswith("links.")
        },
        strict=True,
    )
    ablated = copy.deepcopy(model.links)
    layer = ablated.get_submodule("messages")
    assert (
        isinstance(layer, torch.nn.Linear)
        and layer.bias is None
        and layer.weight.norm() > 0
    )
    layer.weight.zero_()
    return {"cold": model.links, "cross": cross, "no_messages": ablated}


def run_split(
    src: ModuleType,
    env: object,
    model: LinkedStudent,
    split: str,
    n: int,
    direct: Tensor,
) -> tuple[Tensor, Tensor]:
    parts: list[Tensor] = []

    def capture(pred: Tensor, weights: Tensor, bank: Tensor) -> Tensor:
        parts.append(
            src.recover(pred, src.adjust(weights, direct, "reliability"), bank)
        )
        return src.recover(pred, weights, bank)

    with patch.object(src.inference, "recover", capture):
        predicted = src.inference.predict_split(
            model, env, split, torch.arange(n, device="cuda")
        )
    adjusted = torch.cat(parts)
    assert adjusted.shape == (n, 5000) and model.eval_logits.shape == (n, 1703)
    assert torch.isfinite(adjusted).all() and torch.isfinite(model.eval_logits).all()
    return predicted, adjusted


@torch.no_grad()
def main() -> None:
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    base = Path(os.environ["BASE"]).resolve()
    arm = os.environ["CONDITION"]
    other = {"joint": "response", "response": "joint"}[arm]
    key = sys.argv[1]
    seed = int(key.split("_")[1])
    assert key == f"a_{seed}" and seed in (123464, 123465, 123466)
    root = base / f"model_{arm}"
    assert root == Path.cwd()
    folder, other_folder = root / key, base / f"model_{other}" / key
    train = sha(base / "train.pt")
    own_sha = verify(folder, arm, seed, train)
    other_sha = verify(other_folder, other, seed, train)
    src = import_module("arm.predict")
    assert src.__file__ and Path(src.__file__).resolve() == root / "arm/predict.py"
    assert Path(src.inference.__file__).resolve().is_relative_to(folder / "lib")
    data, env, model = restore(src, folder, seed)
    assert model.condition == arm and model.variant == "cold"
    with np.load(src.NOISE) as noise:
        np.testing.assert_array_equal(noise["perts"], data.perturbations["fit"])
        direct = torch.tensor(noise["weight"], device="cuda")
    output: dict[str, Any] = dict(
        condition=arm,
        donor=other,
        seed=seed,
        recipient_sha256=own_sha,
        donor_sha256=other_sha,
        recipient_complete=sha(base / "results" / f"{arm}_{seed}" / "complete"),
        donor_complete=sha(base / "results" / f"{other}_{seed}" / "complete"),
    )
    with (
        np.load(folder / "predictions.npz") as cold,
        np.load(other_folder / "predictions.npz") as donor,
    ):
        for route, head in heads(model, other_folder, seed).items():
            model.links = head
            for split in ("tune", "hold"):
                names = np.asarray(data.perturbations[split])
                for reference in (cold, donor):
                    np.testing.assert_array_equal(names, reference[split + "_names"])
                output[split + "_names"] = names
                raw, adjusted = run_split(src, env, model, split, len(names), direct)
                tag = f"{split}_{route}"
                output[tag] = adjusted.cpu().numpy()
                output[tag + "_logits"] = model.eval_logits.cpu().numpy()
                if route == "cold":
                    np.testing.assert_allclose(
                        output[tag], cold[split], rtol=1e-5, atol=1e-6
                    )
                    if split == "tune":
                        with np.load(folder / "tune_predictions.npz") as saved:
                            np.testing.assert_allclose(
                                raw.cpu().numpy(),
                                saved["prediction"],
                                rtol=1e-5,
                                atol=1e-6,
                            )
                if route in ("cold", "cross"):
                    ref = cold if route == "cold" else donor
                    np.testing.assert_allclose(
                        output[tag + "_logits"],
                        ref[split + "_logits"],
                        rtol=1e-5,
                        atol=1e-6,
                    )
    out = base / "crossover" / f"{arm}_{seed}.npz"
    out.parent.mkdir(exist_ok=True)
    with out.open("xb") as fp:
        np.savez_compressed(fp, **output)
    print("VERIFIED", arm, seed, own_sha, other_sha, sha(out), flush=True)


if __name__ == "__main__":
    main()
