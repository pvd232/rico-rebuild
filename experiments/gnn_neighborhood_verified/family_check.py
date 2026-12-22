"""Compare H's starting coordinates with the repository's Family64 estimator."""

import json

import numpy as np
import torch
from torch.nn.functional import normalize

from rico.domain.response_geometry import fit_projection
from rico.priors.supervised_family import fit_grouped

from .compare_e import truth
from .replicate import SEEDS, digest, folder


def main() -> None:
    root = truth.parents[1] / "frozen/work"
    prior = root / "priors.npz"
    dep = root / "sensitivity/independent/dependency.pt"
    assert (
        digest(prior)
        == "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94"
    )
    assert (
        digest(dep)
        == "0ac662d97f31ea97e04e60a349553f3e41f58b60fcdf2b1f0c9ced62b772540e"
    )
    with np.load(prior) as source:
        x = torch.tensor(source["modern_annotations"], dtype=torch.float64)
    assert x.shape == (2057, 6766)
    fit = torch.arange(1703)
    memory = torch.load(dep, weights_only=True, map_location="cpu")["memory"]
    frame, _ = fit_projection(memory, 64, center=True, whiten=True)
    reference, _, _ = fit_grouped(
        {"annotations": x}, fit, frame, {"annotations": 1.0}, base_ridge=100000.0
    )
    sd = x[fit].std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    x = (x - x[fit].mean(0)) / sd.clamp_min(floor)
    x[:, sd == 0] = 0
    x = ((x - x[fit].mean(0)) / 6766**0.5).float()
    weights = [
        torch.load(
            folder("H", s) / "initial.pt", weights_only=True, map_location="cpu"
        )["step_weight"]
        for s in SEEDS
    ]
    assert all(torch.equal(w, weights[0]) for w in weights)
    value = x @ weights[0]
    value = (value - value[fit].mean(0)) / value[fit].std(0, unbiased=False)
    assert torch.equal(value[:, :64].repeat(1, 4), value)
    rms = (value[:, :64] - reference).double().square().mean().sqrt().item()

    def cosine(a: torch.Tensor) -> torch.Tensor:
        z = normalize(a.double(), dim=1)
        return z[1703:1785] @ z[fit].T

    a, b = cosine(value), cosine(reference)
    gap = (a - b).abs().max().item()
    assert rms < 1e-4 and gap < 1e-4
    print(
        json.dumps(
            dict(
                dependency=digest(dep),
                prior=digest(prior),
                rms=rms,
                max_tune_fit_cosine_error=gap,
                nearest_fit_matches=int((a.argmax(1) == b.argmax(1)).sum()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
