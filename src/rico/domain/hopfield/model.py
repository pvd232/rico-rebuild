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


class _DescriptorTransformer(nn.Module):
    """Encode the three 64D direct-SVD descriptor blocks with self-attention."""

    def __init__(
        self,
        in_dim: int,
        token_dim: int,
        latent_dim: int,
        heads: int,
        layers: int,
    ) -> None:
        super().__init__()
        if in_dim != 192:
            raise ValueError("block-transformer Q/K requires the 192D paper descriptor")
        if token_dim % heads != 0:
            raise ValueError("transformer token width must be divisible by attention heads")
        self.block_width = 64
        self.projections = nn.ModuleList(
            nn.Linear(self.block_width, token_dim) for _ in range(3)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.type_embedding = nn.Parameter(torch.zeros(1, 4, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=2 * token_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(token_dim)
        self.output = nn.Linear(token_dim, latent_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        blocks = value.split(self.block_width, dim=1)
        if len(blocks) != 3:
            raise ValueError("paper descriptor must split into exactly three 64D blocks")
        tokens = torch.stack(
            [projection(block) for projection, block in zip(self.projections, blocks)],
            dim=1,
        )
        cls = self.cls_token.expand(value.shape[0], -1, -1)
        encoded = self.encoder(torch.cat((cls, tokens), dim=1) + self.type_embedding)
        return functional.normalize(
            self.output(self.output_norm(encoded[:, 0])),
            dim=1,
        )


class HopfieldEncoder(nn.Module):
    """Encode direct-SVD perturbation descriptors into query, key, and value spaces."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        latent_dim: int,
        *,
        architecture: str = "shared_mlp",
        transformer_token_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        value_rank: int = 64,
        value_residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.value_residual_scale = float(value_residual_scale)
        if architecture == "shared_mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, latent_dim),
            )
            self.query_net = None
            self.key_net = None
            self.value_down = None
            self.value_up = None
        elif architecture == "block_transformer_qkv":
            self.net = None
            self.query_net = _DescriptorTransformer(
                in_dim,
                transformer_token_dim,
                latent_dim,
                transformer_heads,
                transformer_layers,
            )
            self.key_net = _DescriptorTransformer(
                in_dim,
                transformer_token_dim,
                latent_dim,
                transformer_heads,
                transformer_layers,
            )
            self.value_down = nn.Linear(210, value_rank, bias=False)
            self.value_up = nn.Linear(value_rank, 210, bias=False)
            nn.init.zeros_(self.value_up.weight)
        else:
            raise ValueError(f"unsupported Hopfield architecture: {architecture}")

    def encode_query(self, value: torch.Tensor) -> torch.Tensor:
        """Return normalized query embeddings."""
        if self.architecture == "shared_mlp":
            assert self.net is not None
            return functional.normalize(self.net(value), dim=1)
        assert self.query_net is not None
        return self.query_net(value)

    def encode_key(self, value: torch.Tensor) -> torch.Tensor:
        """Return normalized memory-key embeddings."""
        if self.architecture == "shared_mlp":
            assert self.net is not None
            return functional.normalize(self.net(value), dim=1)
        assert self.key_net is not None
        return self.key_net(value)

    def adapt_values(self, coefficients: torch.Tensor) -> torch.Tensor:
        """Apply an identity-initialized low-rank residual adapter to 210D values."""
        if self.architecture == "shared_mlp":
            return coefficients
        assert self.value_down is not None and self.value_up is not None
        residual = self.value_up(functional.gelu(self.value_down(coefficients)))
        return coefficients + self.value_residual_scale * residual

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Compatibility alias for query encoding."""
        return self.encode_query(value)

def configure_reproducible_torch(seed: int, device: torch.device) -> None:
    """Apply deterministic seed and GPU kernel policy."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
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
        "architecture": config.architecture,
        "transformer_token_dim": config.transformer_token_dim,
        "transformer_heads": config.transformer_heads,
        "transformer_layers": config.transformer_layers,
        "value_rank": config.value_rank,
        "value_residual_scale": config.value_residual_scale,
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
        architecture=str(loaded.get("architecture", "shared_mlp")),
        transformer_token_dim=int(loaded.get("transformer_token_dim", 128)),
        transformer_heads=int(loaded.get("transformer_heads", 4)),
        transformer_layers=int(loaded.get("transformer_layers", 2)),
        value_rank=int(loaded.get("value_rank", 64)),
        value_residual_scale=float(loaded.get("value_residual_scale", 0.25)),
    ).to(device)
    model.load_state_dict(loaded["state_dict"])
    model.eval()
    return loaded, model
