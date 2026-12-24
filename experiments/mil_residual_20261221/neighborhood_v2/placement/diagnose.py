"""Capture TUNE donor probabilities from the saved model and reproduce its output."""

import os
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

from .contracts import Environment, Student


def main() -> None:
    predict = import_module("arm.predict")
    inference = predict.inference
    original = inference.predict_split
    folder = Path(os.environ["V2_OUT"])
    baseline = np.load(folder / "predictions.npz")
    captured: list[Tensor] = []

    class Done(Exception):
        pass

    def collect(pred: Tensor, w: Tensor, bank: Tensor) -> Tensor:
        captured.append(w)
        return predict.recover(pred, predict.adjust(w, direct, "reliability"), bank)

    direct = torch.tensor(
        np.load(Path(os.environ["J"]) / "arm/noise.npz")["weight"], device="cuda"
    )

    @torch.no_grad()
    def replay(model: Student, env: Environment, split: str, rows: Tensor) -> None:
        assert split == "tune"
        with patch.object(inference, "recover", collect):
            y = original(model, env, split, rows)
        np.testing.assert_array_equal(y.cpu().numpy(), baseline["tune"])
        q = torch.cat(captured)
        assert q.shape == (82, 1703)
        np.savez(
            folder.parent.parent / ("donor_" + os.environ["V2_ARM"] + ".npz"),
            q=q.cpu().numpy(),
            prediction=y.cpu().numpy(),
            fit=env.targets["fit"].cpu().numpy(),
            names=baseline["tune_names"],
        )
        print("DONOR_REPLAY_OK", q.shape)
        raise Done

    try:
        with patch.object(inference, "predict_split", replay):
            predict.replay()
    except Done:
        return
    raise RuntimeError("Missing replay")


if __name__ == "__main__":
    main()
