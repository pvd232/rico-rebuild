"""Probe whether direct process membership carries additional donor information.

Run from the scoring workspace on CPU with wide/paired/libs/mask256/lib on
PYTHONPATH. This is a proxy diagnostic, independent of the final MIL decoder.
No model is fitted and no response-derived process weights enter the scores.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from rico.domain.mil.programs import ProcessProgramEncoder

N = 1703
SEEDS = (123464, 123465, 123466)


def predict(sim: Tensor, values: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Use the same 16 donors and temperature as the graph imputation operation."""
    logits, ids = sim.topk(16, dim=1)
    prediction = ((logits / 0.18).softmax(1)[:, :, None] * values[ids]).sum(1)
    centered = normalize(
        prediction.double() - prediction.double().mean(1, keepdim=True)
    )
    return (centered * target).sum(1), ids


def summarize(samples: dict[str, list[Tensor]]) -> dict[str, object]:
    """Pair by perturbation and average the three individual scores before resampling."""
    scores = {k: torch.stack(v).double() for k, v in samples.items()}
    diff = (scores["joint"] - scores["annotation"]).mean(0)
    draws = np.random.default_rng(1221).integers(len(diff), size=(20000, len(diff)))
    return dict(
        means={k: v.mean().item() for k, v in scores.items()},
        delta=diff.mean().item(),
        wins=int((diff > 0).sum()),
        n=len(diff),
        seed_deltas=(scores["joint"] - scores["annotation"]).mean(1).tolist(),
        interval=np.quantile(diff.numpy()[draws].mean(1), [0.025, 0.975]).tolist(),
    )


@torch.no_grad()
def run() -> None:
    data = torch.load(
        "raw/work/sensitivity/independent/response_data.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )["data"]
    graph = {k: np.asarray(v) for k, v in data["mechanism_graph"].items()}
    # A dummy basis satisfies the constructor. Only activities() is used, before
    # projection into the expression basis or fitting any model parameters.
    program = ProcessProgramEncoder(graph, torch.zeros(5000, 128))
    rows = torch.cat([data["split_rows"][s] for s in ("fit", "tune", "hold")])
    assert torch.equal(rows, torch.arange(2057))
    p = torch.cat([program.activities(q) for q in rows.split(64)])
    assert p.shape == (2057, 2981)
    with np.load("work/priors.npz") as prior:
        x = torch.tensor(prior["modern_annotations"], dtype=torch.float64)
    sd = x[:N].std(0, unbiased=False)
    x = (x - x[:N].mean(0)) / sd.clamp_min(
        (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    )
    x -= x[:N].mean(0)
    x = (x / x.shape[1] ** 0.5).float()
    supported = p[:N].abs().sum(1) > 0
    idx = torch.where(supported)[0]
    order = torch.arange(N)
    order[idx] = idx[
        torch.randperm(len(idx), generator=torch.Generator().manual_seed(1221))
    ]
    result: dict[str, object] = {"fit_covered": int(supported.sum())}
    for split in ("tune", "hold"):
        samples: dict[str, list[Tensor]] = {
            k: []
            for k in ("annotation", "joint", "permuted", "overlap", "fixed", "bounded")
        }
        local = (
            np.arange(82)
            if split == "tune"
            else np.load("work/M/benchmark_split.npz")["rows"]
        )
        pos = data["split_rows"][split][torch.tensor(local.astype(np.int64))]
        assert int(pos.min()) >= N
        truth = np.load(
            "work/M/tune_truth.npz" if split == "tune" else "work/M/benchmark_truth.npz"
        )
        np.testing.assert_array_equal(
            np.asarray(data["perturbations"][split])[local], truth["perts"]
        )
        y = torch.tensor(truth["historical"], dtype=torch.float64)
        target = normalize(y - y.mean(1, keepdim=True))
        proc = p[pos] @ p[:N].T
        for seed in SEEDS:
            ck = torch.load(
                Path(f"wide/mask256_{seed}/model.pt"),
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
            h = x @ ck["model"]["step_weight"]
            h = normalize(
                (h - h[:N].mean(0)) / h[:N].std(0, unbiased=False).clamp_min(1e-6)
            )
            sim = h[pos] @ h[:N].T
            first, base = predict(sim, data["fit_truth"], target)
            second, other = predict(sim + proc, data["fit_truth"], target)
            null, _ = predict(sim + proc[:, order], data["fit_truth"], target)
            # Retain annotation neighbors. Test equal cosine weights and a
            # bounded correction of at most one logit per selected donor.
            for tag, weight in (("fixed", 1.0), ("bounded", 0.18)):
                combined = sim + weight * proc
                restricted = torch.full_like(sim, -torch.inf).scatter_(
                    1, base, combined.gather(1, base)
                )
                current, chosen = predict(restricted, data["fit_truth"], target)
                assert torch.equal(chosen.sort(1).values, base.sort(1).values)
                samples[tag].append(current)
            samples["annotation"].append(first)
            samples["joint"].append(second)
            samples["permuted"].append(null)
            samples["overlap"].append(
                (base[:, :, None] == other[:, None, :]).any(2).float().mean(1)
            )
        result[split] = dict(
            summarize(samples),
            fixed_support={
                k: summarize({"joint": samples[k], "annotation": samples["annotation"]})
                for k in ("fixed", "bounded")
            },
            covered=int((p[pos].abs().sum(1) > 0).sum()),
            shared=int((proc.max(1).values > 0).sum()),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
