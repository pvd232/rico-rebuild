"""Reconstruct the final student inputs from a matched pair of RTX checkpoints."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .fusion import fuse


def digest(p: Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def annotations() -> Tensor:
    p = Path("frozen/work/priors.npz")
    assert (
        digest(p) == "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94"
    )
    with np.load(p) as archive:
        x = torch.tensor(
            archive["modern_annotations"], device="cuda", dtype=torch.float64
        )
    sd = x[:1703].std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    x = (x - x[:1703].mean(0)) / sd.clamp_min(floor)
    x = x - x[:1703].mean(0)
    inactive = x[:1703].abs().amax(0) == 0
    assert int(inactive.sum()) == 403
    x[:, inactive] = 0
    return (x / x.shape[1] ** 0.5).float()


def describe(x: Tensor) -> dict[str, Any]:
    assert torch.isfinite(x).all() and x.norm(dim=1).min() > 0
    u = torch.nn.functional.normalize(x.double(), dim=1)
    sim = (u @ u.T).cpu()
    upper = sim[torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)]
    return dict(
        distinct=int(x.cpu().unique(dim=0).size(0)),
        pairs=int(upper.numel()),
        nearly_one=int((upper > 1 - 1e-7).sum()),
        median_cosine=float(upper.median()),
        mean_cosine=float(upper.mean()),
    )


@torch.no_grad()
def inspect(seed: int) -> None:
    assert (
        digest(Path("dual.pt"))
        == "42a6f6a6a91d4dc6019d4def356f801e3fe95cefe94b40edd367d8f5680651e0"
    )
    ppi = torch.load("dual.pt", weights_only=True, mmap=True, map_location="cpu")[
        "identity"
    ].cuda()
    missing = ~ppi[:, :112].any(1)
    physical = ppi[:, 112:].any(1)
    assert int(missing.sum()) == 175 and int((missing & physical).sum()) == 169
    x = annotations()
    for arm, folder in (("dual", "frozen"), ("gate", "gate")):
        root = Path(folder) / f"a_{seed}"
        ck = root / "model.pt"
        h = digest(ck)
        assert h + "  model.pt" in (root / "ck.sha").read_text().splitlines()
        state = torch.load(ck, weights_only=True, mmap=True, map_location="cpu")[
            "model"
        ]
        anno = x @ state["step_weight"].cuda()
        anno = (anno - anno[:1703].mean(0)) / anno[:1703].std(
            0, unbiased=False
        ).clamp_min(1e-6)
        features = torch.cat((anno, ppi), 1)
        data: dict[str, Any] = dict(model=h, arm=arm, seed=seed)
        if arm == "gate":
            features, g = fuse(features, state["fusion_weight"].cuda())
            with np.load(root / "predictions.npz") as z:
                saved = np.concatenate(
                    [z["gain_" + s] for s in ("fit", "tune", "hold")]
                )
                np.testing.assert_allclose(g.cpu().numpy(), saved, atol=2e-6, rtol=2e-5)
            assert (g[missing, 1] == 0).all() and (g[~physical, 2] == 0).all()
            assert (g[missing & ~physical, 0] == 1).all()
            assert torch.isfinite(g).all()
            for key, idx in {
                "both": ~missing & physical,
                "physical_only": missing & physical,
                "hold_missing": missing
                & (torch.arange(len(x), device=x.device) >= 1785),
            }.items():
                data[key] = dict(
                    n=int(idx.sum()),
                    mean=g[idx].mean(0).tolist(),
                    sd=g[idx].std(0, unbiased=False).tolist(),
                )
        data["missing_string_inputs"] = describe(features[missing])
        Path(f"results/{arm}_{seed}/geometry.json").write_text(
            json.dumps(data, indent=2) + "\n"
        )
        print(json.dumps(data), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    inspect(int(sys.argv[1]))
