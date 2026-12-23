"""Changes isolated to one MIL run. Import from the private training library."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import nn
from torch.nn import Module
from torch.nn import functional as F

if TYPE_CHECKING:
    from rico.domain.mil.inputs import PreparedResponseData, ResponseEnvironment
    from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval


def intervene(arm: str, data: PreparedResponseData, state: dict, update: dict) -> None:
    """Separate the input to the control predictor from the primary identity."""
    assert update.pop("perturbations") == data.perturbations
    rows = data.split_rows["fit"]
    if arm == "rc":
        for key in ("control_family", "control", "control_model"):
            state[key] = update[key]
    elif arm == "cr":
        for key in ("family", "student_family", "proxy_family", "family_target"):
            state[key] = update[key]
    elif arm == "complement":
        r, c = state["family"].double(), update["family"].double()
        design = torch.cat([r, torch.ones_like(r[:, :1])], 1)
        # The pseudoinverse also handles collinear response coordinates.
        e = c - design @ (torch.linalg.pinv(design[rows]) @ c[rows])
        assert (design[rows].T @ e[rows]).abs().max() < 1e-6
        f = r + e
        x = (
            (f - f[rows].mean(0)) / f[rows].std(0, unbiased=False).clamp_min(1e-6)
        ).float()
        state["student_family"] = state["proxy_family"] = x
    else:
        assert arm in ("graph", "rank8")
    data.identity[:, :64] = state["family"]


def attach(
    model: PriorWeightedDonorRetrieval,
    arm: str,
    seed: int,
    priors: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Add parameters after baseline initialization to preserve the paired RNG stream."""
    params = []
    if arm == "graph":
        for layer in model.core.layers:
            p = nn.Parameter(torch.zeros(64, 1, device="cuda"))
            layer.register_parameter("node_share", p)
            params.append(p)
        assert len(params) == 2
    elif arm == "rank8":
        x = torch.tensor(
            np.load(Path(priors))["modern_annotations"],
            device="cuda",
            dtype=torch.float32,
        )
        assert x.shape == (2057, 6766)
        # Prepared rows are FIT, TUNE, HOLD in order. The scale floor matches grouped ridge.
        fit = x[:1703]
        sd = fit.std(0, unbiased=False)
        x = (x - fit.mean(0)) / sd.clamp_min(
            (sd.square().mean().sqrt() * 0.01).clamp_min(1e-6)
        )
        model.register_buffer("annotations", x / x.shape[1] ** 0.5, persistent=False)
        generator = torch.Generator(device="cuda").manual_seed(seed + 528)
        model.left = nn.Parameter(torch.zeros(6766, 8, device="cuda"))
        model.right = nn.Parameter(
            torch.randn(8, 64, device="cuda", generator=generator) / 8
        )
        params = [model.left, model.right]
    if params and optimizer is not None:
        optimizer.add_param_group(
            dict(
                params=params,
                multiplier=0.1 if arm == "rank8" else 1.0,
                weight_decay=0.0001,
            )
        )


def share(layer: Module, target: torch.Tensor) -> torch.Tensor:
    """Move the original log odds by at most one. Missing groups stay masked."""
    logit = cast(torch.Tensor, layer.regulatory_share_logit)
    if hasattr(layer, "node_share"):
        logit = (
            logit
            + (
                F.layer_norm(target, (64,)) @ cast(torch.Tensor, layer.node_share)
            ).tanh()
        )
    return logit.sigmoid()


def delta(model: Module, split: str) -> torch.Tensor:
    """The same factors map donor and query annotations into identity space."""
    lo, hi = {"fit": (0, 1703), "tune": (1703, 1785), "hold": (1785, 2057)}[split]
    return (
        cast(torch.Tensor, model.annotations)[lo:hi] @ cast(torch.Tensor, model.left)
    ) @ cast(torch.Tensor, model.right)


def features(model: Module, env: ResponseEnvironment, split: str) -> torch.Tensor:
    x = env.context["student_features"][split]
    if not hasattr(model, "left"):
        return x
    return torch.cat([x[:, :64] + delta(model, split), x[:, 64:]], 1)
