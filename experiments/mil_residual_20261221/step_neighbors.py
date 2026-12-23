"""Measure changes in annotation similarity on TUNE without reading response labels.

This diagnostic scores candidate neighborhoods for the 82 TUNE roots.
It does not measure final retrieval probabilities or reconstruct hidden batches.
"""

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .step_init import ARMS, FIT, annotations, check_prior, normalize
from .train import digest


def nearest(values: Tensor) -> Tensor:
    """Use the FIT-normalized coordinates and the original cosine similarity."""
    unit = F.normalize(normalize(values), dim=1)
    return (unit[FIT:1785] @ unit[:FIT].T).topk(16, dim=1).indices


@torch.no_grad()
def main() -> None:
    prior = Path("work/priors.npz")
    check_prior(prior)
    x = annotations(prior)
    x = (x / x.shape[1] ** 0.5).float()
    # Features constant in FIT have zero centered training input. A graph
    # that visits other roots can still send gradients to their parameters.
    inactive = x[:FIT].abs().amax(0) == 0
    results = {}
    for arm in ARMS[1:]:
        for seed in range(123464, 123467):
            name = f"{arm}_{seed}"
            folder = Path("step") / name
            path = folder / "model.pt"
            sha = digest(path)
            assert sha == (folder / "model.sha").read_text().split()[0]
            ck = torch.load(path, map_location="cuda", weights_only=True)
            assert ck["seed"] == seed
            before = ck["dependency"]["family"]
            w = ck["model"]["step_weight"]
            after = normalize(x @ w)
            removed = w.clone()
            removed[inactive] = 0
            restricted = normalize(x @ removed)
            d = after[FIT:1785] - restricted[FIT:1785]
            active = w.abs().amax(1) > 0
            a, b = nearest(before), nearest(after)
            common = (a[:, :, None] == b[:, None, :]).any(2).sum().item()
            results[name] = dict(
                model=sha,
                constant_fit=int(inactive.sum()),
                nonzero_weights_on_constant=int((active & inactive).sum()),
                tune_rms_removed=float(d.square().mean().sqrt()),
                restricted_tune_rms=float(
                    (restricted[FIT:1785] - before[FIT:1785]).square().mean().sqrt()
                ),
                top1=int((a[:, 0] == b[:, 0]).sum()),
                shared=int(common),
                overlap=common / (82 * 16),
                cosine=float(
                    F.cosine_similarity(before[FIT:1785], after[FIT:1785], dim=1)
                    .double()
                    .mean()
                ),
            )
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
