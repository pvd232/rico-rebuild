"""Run the 180 full-bank W updates on the corrected U checkpoint."""

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .contracts import Environment, Student
from .hooks import infer
from .neighbors import sha, targets, unit_rows


@torch.enable_grad()
def update(model: Student, env: Environment, folder: Path) -> None:
    ids, p, ties = targets(env.targets["fit"])
    assert not ties
    meta = json.loads((folder / "init.json").read_text())
    assert sha(ids) == meta["ids"] and sha(p) == meta["probabilities"]
    t = p.new_zeros((1703, 1703)).scatter_(1, ids, p)
    x = model.step_x[:1703].contiguous()
    w = torch.nn.Parameter(model.step_weight.detach().clone())
    opt = torch.optim.AdamW([w], lr=0.0008, weight_decay=0.0001, foreach=False)
    history = []
    for step in range(181):
        opt.zero_grad(set_to_none=True)
        v = unit_rows(x @ w)
        logits = (v @ v.T / 0.1).fill_diagonal_(-1e9)
        ce = -(t * logits.log_softmax(1)).sum(1).mean()
        if step in (0, 10, 45, 90, 128, 180):
            overlap = (t.gather(1, logits.topk(16, 1).indices) > 0).float().mean()
            history.append([step, float(ce.detach()), float(overlap)])
        if step < 180:
            ce.backward()
            opt.step()
    assert int(opt.state[w]["step"]) == 180 and torch.isfinite(w).all()
    assert not w[model.inactive_rows].count_nonzero()
    with torch.no_grad():
        model.step_weight.copy_(w)
        torch.save(w.detach().cpu(), folder / "A.pt")
    (folder / "A.json").write_text(
        json.dumps(dict(history=history, weight=sha(w), start=sha(x)), indent=2)
    )


def main() -> None:
    predict = import_module("arm.predict")

    folder = Path(os.environ["V2_OUT"])
    baseline = np.load(folder / "predictions.npz")

    class Done(Exception):
        pass

    original = predict.inference.predict_split

    def continuation(
        model: Student, env: Environment, *args: object, **kwargs: object
    ) -> None:
        results = {}
        before = {k: sha(v) for k, v in model.state_dict().items()}
        with (
            patch.object(predict.inference, "predict_split", original),
            patch.object(predict.inference, "recover", predict.recover),
        ):
            for split in ("tune", "hold"):
                y, _ = infer(model, env, split)
                np.testing.assert_array_equal(y.cpu().numpy(), baseline[split])
            update(model, env, folder)
            for split in ("tune", "hold"):
                y, weights = infer(model, env, split)
                assert torch.isfinite(y).all()
                results[split] = y.cpu().numpy()
                results[split + "_names"] = baseline[split + "_names"]
                results[split + "_eff"] = weights.cpu().numpy()
        changed = [k for k, v in model.state_dict().items() if sha(v) != before[k]]
        assert changed == ["step_weight"], changed
        np.savez(folder / "A.npz", **results)
        print("A_OK", changed)
        raise Done

    try:
        with patch.object(predict.inference, "predict_split", continuation):
            predict.replay()
    except Done:
        return
    raise RuntimeError(sys.argv)


if __name__ == "__main__":
    main()
