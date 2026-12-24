"""Cell-response attention teacher and resident sampling, with explicit data inputs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Literal, cast, override

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .inputs import FeatureLayout, PreparedResponseData
from .serialization import seed_all
from .tensors import CellPoolPayload, DependencyState

HIDDEN_DIM = 256
# The initial CPU head consumes random draws before we install the fitted
# response head. Keep those draws reproducible for the original training seeds.
INITIAL_HEAD_WIDTH = 210


class PrivilegedTeacher(nn.Module):
    """Pool the cells of one perturbation into a key and predict its response coefficients."""

    def __init__(self, identity_dim: int, latent_dim: int, cell_width: int) -> None:
        super().__init__()
        self.identity_query = nn.Sequential(
            nn.Linear(identity_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, latent_dim),
        )
        self.response_encoder = nn.Sequential(
            nn.Linear(cell_width, HIDDEN_DIM),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Linear(HIDDEN_DIM, latent_dim),
        )
        self.attn_v = nn.Linear(latent_dim, latent_dim)
        self.attn_w = nn.Linear(latent_dim, 1, bias=False)
        self.cell_self_attn = nn.MultiheadAttention(
            latent_dim,
            num_heads=4,
            batch_first=True,
        )
        self.cell_attn_norm = nn.LayerNorm(latent_dim)
        self.coeff_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, INITIAL_HEAD_WIDTH),
        )

    @override
    def forward(
        self,
        identity: torch.Tensor,
        bag: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cell_h = self.response_encoder(bag)
        identity_h = self.identity_query(identity)
        value_h = cell_h + identity_h[:, None, :]
        context, _ = self.cell_self_attn(
            value_h,
            value_h,
            value_h,
            key_padding_mask=~mask,
            need_weights=False,
        )
        value_h = self.cell_attn_norm(value_h + context)
        logits = self.attn_w(torch.tanh(self.attn_v(value_h))).squeeze(-1)
        logits = logits.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(weights[:, :, None] * value_h, dim=1)
        # Historical contract: normalized pooled vector is the memory identity;
        # coefficient head reads the unnormalized pooled representation.
        return F.normalize(pooled, dim=1), self.coeff_head(pooled)


class CellResponseTeacher(nn.Module):
    """Condition cell attention on Family, STRING and control-cluster coordinates."""

    @classmethod
    def from_inputs(
        cls,
        data: PreparedResponseData,
        state: DependencyState,
        pool: ResidentCellPool,
        seed: int,
    ) -> CellResponseTeacher:
        """Match one bag and one response to each FIT perturbation.

        The key aligns with the cosine-loss anchor. The coefficient head
        predicts coordinates in the fitted basis, whose rank can differ.
        """
        n = len(data.split_rows["fit"])
        basis, anchors = state["basis"], state["anchors"]
        if (
            basis.ndim != 2
            or len(basis) != len(data.gene_ids)
            or not basis.shape[1]
            or state["memory"].shape != (n, basis.shape[1])
        ):
            raise ValueError("FIT memory must match the gene response basis")
        if (
            anchors.ndim != 2
            or len(anchors) != n
            or not anchors.shape[1]
            or anchors.shape[1] % 4
        ):
            raise ValueError("FIT anchor width must support four attention heads")
        if (
            pool.values.ndim != 2
            or not pool.values.shape[1]
            or len(pool.offsets) != n + 1
        ):
            raise ValueError("Expected one cell bag per FIT perturbation")
        controls = state["control"]
        if state.get("identity_encoder") == "learned_g":
            if (
                set(controls) != {"fit"}
                or controls["fit"].shape != (n, 0)
                or data.feature_layout(state).identity != 368
            ):
                raise ValueError(
                    "G teacher requires fixed 256+112 identity and no control features"
                )
            clusters = 0
        else:
            if controls["fit"].ndim != 2 or controls["fit"].shape[1] < 2:
                raise ValueError("Expected at least two control clusters")
            clusters = controls["fit"].shape[1]
            for split, rows in data.split_rows.items():
                if controls[split].shape != (len(rows), clusters):
                    raise ValueError(
                        "Control features must share the fitted cluster axis"
                    )
        return cls(
            layout=data.feature_layout(state),
            cell_width=pool.values.shape[1],
            control_width=clusters,
            latent_width=anchors.shape[1],
            response_width=basis.shape[1],
            device=basis.device,
            seed=seed,
        )

    def __init__(
        self,
        *,
        layout: FeatureLayout,
        cell_width: int,
        control_width: int,
        latent_width: int,
        response_width: int,
        device: torch.device,
        seed: int,
    ) -> None:
        super().__init__()
        seed_all(seed)
        self.encoder = PrivilegedTeacher(layout.family, latent_width, cell_width)
        devices: list[int] = [device.index or 0] if device.type == "cuda" else []
        # Begin with a Family-only query. Additional columns have zero
        # weights until the teacher learns how much to use them.
        input_width = layout.identity + control_width
        self.encoder.to(device)
        with torch.random.fork_rng(devices=devices):
            old = cast(nn.Linear, self.encoder.identity_query[0])
            expanded = nn.Linear(input_width, old.out_features, device=device)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, : layout.family].copy_(old.weight)
                expanded.bias.copy_(old.bias)
            self.encoder.identity_query[0] = expanded
            self.gamma = nn.Linear(input_width, latent_width, device=device)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.gamma.bias)
        if response_width != INITIAL_HEAD_WIDTH:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed + 419)
                old = cast(nn.Linear, self.encoder.coeff_head[-1])
                self.encoder.coeff_head[-1] = nn.Linear(
                    old.in_features, response_width, device=device
                )

    @override
    def forward(
        self, identity: torch.Tensor, bag: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.encoder
        value = (1.0 + self.gamma(identity)[:, None]) * e.response_encoder(bag)
        value = value + e.identity_query(identity)[:, None]
        context, _ = e.cell_self_attn(
            value, value, value, key_padding_mask=~mask, need_weights=False
        )
        value = e.cell_attn_norm(value + context)
        logits = e.attn_w(torch.tanh(e.attn_v(value))).squeeze(-1)
        weights = torch.softmax(logits.masked_fill(~mask, -1.0e9), 1)
        pooled = (weights[:, :, None] * value).sum(1)
        return F.normalize(pooled, dim=1), e.coeff_head(pooled)


class ResidentCellPool:
    """Prepared FIT cell values and deterministic farthest-cell membership."""

    @classmethod
    def from_payload(cls, cells: CellPoolPayload) -> "ResidentCellPool":
        """Bind FIT cell expression, perturbation offsets and sampling indices."""
        if set(cells) != {"values", "offsets", "farthest"}:
            raise ValueError(
                "Expected cell values, perturbation offsets and farthest-cell indices"
            )
        return cls(cells["values"], cells["offsets"], cells["farthest"])

    def __init__(
        self,
        values: torch.Tensor,
        offsets: torch.Tensor | np.ndarray,
        farthest: Mapping[int, torch.Tensor | np.ndarray],
    ) -> None:
        self.values = values
        self.offsets = np.asarray(
            offsets.cpu() if torch.is_tensor(offsets) else offsets, dtype=np.int64
        )
        self.farthest = {
            int(k): np.asarray(v.cpu() if torch.is_tensor(v) else v, dtype=np.int64)
            for k, v in farthest.items()
        }
        if (
            self.offsets[0] != 0
            or self.offsets[-1] != len(values)
            or np.any(np.diff(self.offsets) <= 0)
        ):
            raise ValueError("Invalid FIT cell offsets")
        # Each row index addresses the concatenated FIT cells. A cell from a
        # different perturbation would give the teacher the wrong response.
        for i, rows in self.farthest.items():
            if not 0 <= i < len(self.offsets) - 1 or rows.ndim != 1 or not rows.size:
                raise ValueError(f"Invalid farthest-cell group {i}")
            start, stop = self.offsets[i : i + 2]
            if (
                (rows < start).any()
                or (rows >= stop).any()
                or len(np.unique(rows)) != len(rows)
            ):
                raise ValueError(
                    f"Invalid farthest-cell membership for FIT perturbation {i}"
                )
        self.seen = np.zeros(len(values), np.int32)

    def indices(
        self, i: int, mode: Literal["all", "farthest"], epoch: int = 0
    ) -> np.ndarray:
        start, stop = self.offsets[i : i + 2]
        if mode == "farthest":
            if i not in self.farthest:
                raise ValueError(f"Missing farthest cells for FIT perturbation {i}")
            return self.farthest[i]
        if mode != "all":
            raise ValueError("Unsupported cell sampling mode: " + mode)
        return np.arange(start, stop)

    def view(
        self,
        idx: Sequence[int] | np.ndarray,
        mode: Literal["all", "farthest"],
        epoch: int = 0,
        track: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self.indices(int(i), mode, epoch) for i in idx]
        width = max(map(len, rows))
        gather = np.full((len(rows), width), -1, np.int64)
        for i, row in enumerate(rows):
            gather[i, : len(row)] = row
            if track:
                self.seen[row] += 1
        mask = self.tensor(gather >= 0)
        value = self.values[self.tensor(gather.clip(0))]
        value = value * mask[:, :, None]
        return value, mask

    def chunks(
        self,
        idx: Sequence[int] | np.ndarray,
        mode: Literal["all", "farthest"],
        epoch: int = 0,
    ) -> Iterator[np.ndarray]:
        # Split perturbations, never split a cell's attention context.
        group = list[int]()
        width = 0
        for i in idx:
            n = len(self.indices(int(i), mode, epoch))
            m = max(width, n)
            if group and (len(group) + 1) * m * m > 4_000_000:
                yield np.array(group)
                group = list[int]()
                width = 0
            group.append(int(i))
            width = max(width, n)
        if group:
            yield np.array(group)

    def tensor(self, value: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(value, device=self.values.device)


@torch.no_grad()
def cell_bank(
    model: CellResponseTeacher,
    fit: Mapping[str, torch.Tensor],
    pool: ResidentCellPool,
    mode: Literal["all", "farthest"],
) -> tuple[torch.Tensor, torch.Tensor]:
    keys: list[torch.Tensor] = []
    coeff: list[torch.Tensor] = []
    for block in pool.chunks(np.arange(len(fit["memory"])), mode):
        bag, mask = pool.view(block, mode)
        key, z = model(
            fit["identity"][torch.as_tensor(block, device=fit["memory"].device)],
            bag,
            mask,
        )
        keys.append(key)
        coeff.append(z)
    return torch.cat(keys), torch.cat(coeff)
