"""Two gradient updates on FIT, without reading the reference ridge features."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .train import digest

FIT = 1703
SPLITS = ("fit", "tune", "hold")
ARMS = ("frozen", "learned", "supervised", "proxy", "clean")


def descent(a: Tensor, y: Tensor) -> Tensor:
    """Fit half squared error from zero with step size 1 / ||A||₂²."""
    a, y = a.double(), y.double()
    rate = torch.linalg.eigvalsh(a @ a.T)[-1].reciprocal()
    weight = rate * (a.T @ y)
    return weight + rate * (a.T @ (y - a @ weight))


def normalize(values: Tensor) -> Tensor:
    """Use FIT statistics only, including at evaluation time."""
    fit = values[:FIT]
    return (values - fit.mean(0)) / fit.std(0, unbiased=False).clamp_min(1e-6)


def annotations(path: Path) -> Tensor:
    """Compile the canonical FIT-scaled annotation block in prepared row order."""
    with np.load(path) as archive:
        x = torch.tensor(
            archive["modern_annotations"], device="cuda", dtype=torch.float64
        )
    assert x.shape == (2057, 6766)
    sd = x[:FIT].std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    x = (x - x[:FIT].mean(0)) / sd.clamp_min(floor)
    return x - x[:FIT].mean(0)


@torch.no_grad()
def initialize(path: Path, target: Tensor) -> tuple[Tensor, Tensor]:
    """Rescale weights so features start in standardized units under AdamW."""
    x = annotations(path)
    t = target.double()
    assert t.shape == (FIT, 64)
    w = descent(x[:FIT], t - t.mean(0))
    scale = (x[:FIT] @ w).std(0, unbiased=False).clamp_min(1e-6)
    return (x / x.shape[1] ** 0.5).float(), (w * x.shape[1] ** 0.5 / scale).float()


def check_prior(path: Path) -> str:
    """Bind the unlabelled matrix to the same input snapshot used in the audit."""
    sha = digest(path)
    if sha != "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94":
        raise ValueError("Annotation input differs from the audited prepared prior")
    return sha
