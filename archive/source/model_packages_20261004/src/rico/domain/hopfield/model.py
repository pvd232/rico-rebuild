"""Hopfield encoder neural network architecture and checkpoint serialization."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from rico.domain.hopfield.types import (
    HopfieldArrays,
    HopfieldConstructionConfig,
    HopfieldInputError,
)
from rico.hashing import typed_array_sha256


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

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized retrieval key per input row."""
        return functional.normalize(self.net(value), dim=1)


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


def initialized_parameter_digests(model: HopfieldEncoder) -> dict[str, str]:
    """Return typed array digests for initialized encoder parameters."""
    return {
        name: typed_array_sha256(parameter.detach().cpu().numpy())
        for name, parameter in model.state_dict().items()
    }


def checkpoint_payload(
    model: HopfieldEncoder,
    *,
    arrays: HopfieldArrays,
    config: HopfieldConstructionConfig,
    epoch: int,
) -> dict[str, Any]:
    """Build weights-only-loadable checkpoint payload."""
    return {
        "schema_version": 1,
        "variant_id": config.variant_id,
        "bundle_digest": arrays.bundle_digest,
        "feature_dim": arrays.feature_dim,
        "hidden_dim": config.hidden_dim,
        "latent_dim": config.latent_dim,
        "seed": config.seed,
        "epoch": epoch,
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }


def load_checkpoint(
    path: Path, *, device: torch.device
) -> tuple[dict[str, Any], HopfieldEncoder]:
    """Load governed checkpoint and reconstruct its declared encoder."""
    loaded = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(loaded, dict):
        raise HopfieldInputError("Hopfield checkpoint must contain a mapping")
    required = {
        "bundle_digest",
        "feature_dim",
        "hidden_dim",
        "latent_dim",
        "schema_version",
        "seed",
        "state_dict",
        "variant_id",
    }
    missing = required - set(loaded.keys())
    if missing:
        raise HopfieldInputError(
            f"checkpoint is missing required fields: {sorted(missing)}"
        )
    model = HopfieldEncoder(
        in_dim=int(loaded["feature_dim"]),
        hidden_dim=int(loaded["hidden_dim"]),
        latent_dim=int(loaded["latent_dim"]),
    ).to(device)
    model.load_state_dict(loaded["state_dict"])
    model.eval()
    return loaded, model
