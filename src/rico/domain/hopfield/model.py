"""Encoder and deterministic initialization for asymmetric donor retrieval."""

from __future__ import annotations

import os
import random
from typing import Any, override

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from rico.domain.hopfield.asymmetric.retrieval import EncoderLayout


class HopfieldEncoder(nn.Module):
    """Map perturbation descriptors to a normalized continuous latent retrieval key."""

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    @override
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized retrieval key per input row."""
        return functional.normalize(self.net(value), dim=1)


def restore_encoder(
    saved: dict[str, Any], device: str
) -> tuple[HopfieldEncoder, EncoderLayout | None]:
    """Check the packed input width against the first layer before prediction.

    Earlier checkpoints used 64-column blocks and omitted the Family width.
    Their queries may contain either 64 or 128 coordinates.
    """
    layout = EncoderLayout(**saved["layout"]) if "layout" in saved else None
    width = layout.input_width if layout else EncoderLayout(64, 64).input_width
    if saved["state_dict"]["net.0.weight"].shape[1] != width:
        raise ValueError("Encoder layout differs from the saved first layer")
    model = HopfieldEncoder(width, saved["hidden_dim"], saved["latent_dim"]).to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    return model, layout


def configure_reproducible_torch(
    seed: int,
    device: torch.device,
    *,
    fast_cuda: bool = False,
) -> None:
    """Apply seeded deterministic kernels or an opt-in L4 search profile."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    use_fast_cuda = fast_cuda and device.type == "cuda"
    torch.use_deterministic_algorithms(not use_fast_cuda)
    torch.set_float32_matmul_precision("high" if use_fast_cuda else "highest")
    torch.backends.cuda.matmul.allow_tf32 = use_fast_cuda
    torch.backends.cudnn.allow_tf32 = use_fast_cuda
    torch.backends.cudnn.deterministic = not use_fast_cuda
    torch.backends.cudnn.benchmark = use_fast_cuda
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    torch.set_num_threads(1)
