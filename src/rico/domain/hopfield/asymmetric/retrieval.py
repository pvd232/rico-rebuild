"""Pack query and response features and apply a saved retrieval rule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

# Checkpoints written before numeric rules were saved contain only a label.
# Keep this table unchanged when adding or replacing TUNE candidates.
LEGACY_RULES = {
    "adaptive_current": dict(minimum=0.05, maximum=0.40, midpoint=0.70, slope=25.0),
    "adaptive_moderate": dict(minimum=0.04, maximum=0.30, midpoint=0.70, slope=25.0),
    "fixed_040": dict(fixed=0.040),
    "fixed_055": dict(fixed=0.055),
    "fixed_070": dict(fixed=0.070),
}
REGIMES = {name: rule.copy() for name, rule in LEGACY_RULES.items()}
TOPKS = (200, 300, 400, 600, 800, 960, 1200, 1600)
RESTRICTED_TOPKS = (10, 25, 50, 100)


@dataclass(frozen=True)
class EncoderLayout:
    """The shared encoder takes three blocks, each as wide as one response key.

    A query occupies the last block. When the Family projection has twice as
    many columns as a key, the extra coordinates occupy the first block.
    Measured FIT responses occupy only the middle block.
    """

    family_width: int
    key_width: int

    def __post_init__(self) -> None:
        if self.key_width < 1 or self.family_width not in (
            self.key_width,
            2 * self.key_width,
        ):
            raise ValueError(
                "Family features must fill one or two response-width blocks"
            )

    @classmethod
    def from_fit(cls, family: torch.Tensor, key: torch.Tensor) -> EncoderLayout:
        if family.ndim != 2 or key.ndim != 2 or family.shape[0] != key.shape[0]:
            raise ValueError("FIT queries and response keys must share a row axis")
        return cls(family.shape[1], key.shape[1])

    @property
    def input_width(self) -> int:
        return 3 * self.key_width

    def query(self, family: torch.Tensor) -> torch.Tensor:
        if family.ndim != 2 or family.shape[1] != self.family_width:
            raise ValueError("Query width differs from FIT Family features")
        first = family[:, : self.key_width]
        zero = torch.zeros_like(first)
        extra = (
            family[:, self.key_width :] if self.family_width > self.key_width else zero
        )
        return torch.cat((extra, zero, first), dim=1)

    def response(self, key: torch.Tensor) -> torch.Tensor:
        if key.ndim != 2 or key.shape[1] != self.key_width:
            raise ValueError("Response width differs from the FIT keys")
        zero = torch.zeros_like(key)
        return torch.cat((zero, key, zero), dim=1)


def views(family: torch.Tensor, response: torch.Tensor | None = None) -> torch.Tensor:
    """Pack the original 64-coordinate response bank for standalone sweeps."""
    if family.ndim != 2:
        raise ValueError("Family features must be a matrix")
    layout = EncoderLayout(family.shape[1], 64)
    if response is None:
        return layout.query(family)
    if response.shape != family.shape:
        raise ValueError("FIT response and identity axes differ")
    if family.shape[1] != layout.key_width:
        raise ValueError("Response and Family features must each fill one block")
    return torch.cat((torch.zeros_like(family), response, family), dim=1)


def calibrated_weights(
    sim: torch.Tensor, policy: dict[str, Any], bonus: torch.Tensor | None = None
) -> torch.Tensor:
    """Weight the closest FIT responses using the selected temperature.

    A ranking bonus affects the chosen rows. The adaptive temperature still
    depends on the largest unadjusted cosine similarity for each query.
    """
    rule = (
        policy["temperature"]
        if "temperature" in policy
        else LEGACY_RULES[policy["regime"]]
    )
    score = sim if bonus is None else sim + bonus
    selected = torch.topk(score, k=min(int(policy["topk"]), score.shape[1]), dim=1)
    if "fixed" in rule:
        tau = torch.full(
            (len(sim), 1), rule["fixed"], device=sim.device, dtype=sim.dtype
        )
    else:
        maxsim = sim.max(1, keepdim=True).values
        tau = rule["minimum"] + (rule["maximum"] - rule["minimum"]) * torch.sigmoid(
            rule["slope"] * (rule["midpoint"] - maxsim)
        )
    return torch.zeros_like(sim).scatter(
        1, selected.indices, F.softmax(selected.values / tau, dim=1)
    )
