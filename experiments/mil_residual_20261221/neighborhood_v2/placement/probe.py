"""Evaluate a fixed epoch-16 checkpoint on epoch-16 FIT masks and locked TUNE."""

import json
import os
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

from .contracts import Environment, Student
from .neighbors import sha, targets
from .visible import visible_loss


def main() -> None:
    predict = import_module("arm.predict")
    inference = predict.inference
    original = inference.predict_split
    folder = Path(os.environ["V2_OUT"])
    baseline = np.load(folder / "predictions.npz")
    init = json.loads((folder / "init.json").read_text())
    steps = [json.loads(s) for s in (folder / "steps.jsonl").read_text().splitlines()][
        -14:
    ]
    result: dict[str, Any] = {}
    direct = torch.tensor(
        np.load(Path(os.environ["J"]) / "arm/noise.npz")["weight"], device="cuda"
    )

    class Done(Exception):
        pass

    def collect(pred: Tensor, w: Tensor, bank: Tensor) -> Tensor:
        result["q"] = w.cpu().numpy()
        return predict.recover(pred, predict.adjust(w, direct, "reliability"), bank)

    @torch.no_grad()
    def replay(model: Student, env: Environment, split: str, rows: Tensor) -> None:
        assert split == "tune"
        with patch.object(inference, "recover", collect):
            y = original(model, env, split, rows)
        np.testing.assert_array_equal(y.cpu().numpy(), baseline["tune"])
        target = targets(env.targets["fit"])
        assert sha(target[0]) == init["ids"] and sha(target[1]) == init["probabilities"]
        order = torch.randperm(
            1703,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(123464 + 29 + 16),
        )
        hiding = torch.Generator(device="cuda").manual_seed(123464 + 7441 + 16)
        ce = []
        for r, step in zip(order.split(128), steps, strict=True):
            hidden = env.episodes.hide(r, hiding)
            assert sha(r) == step["rows"] and sha(hidden) == step["hidden"]
            with model.core.reuse_evidence():
                ce.append(
                    float(
                        visible_loss(
                            model, env, r, hidden, target, dict(step=step["step"])
                        )
                    )
                )
        assert np.isfinite(ce).all() and len(ce) == 14
        np.savez(
            folder.parent.parent / ("probe_" + os.environ["LABEL"] + ".npz"),
            **result,
            ce=ce,
            prediction=y.cpu().numpy(),
            names=baseline["tune_names"],
        )
        print("PROBE_OK", os.environ["LABEL"], ce)
        raise Done

    try:
        with patch.object(inference, "predict_split", replay):
            predict.replay()
    except Done:
        return
    raise RuntimeError("missing probe")


if __name__ == "__main__":
    main()
