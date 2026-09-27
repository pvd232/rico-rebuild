"""Research readout policies with the production grid as an exact default."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rico.domain.asymmetric_calibrated import calibrated_weights as legacy_weights


def calibrated_weights(similarity: Tensor, policy: dict[str, Any]) -> Tensor:
    """Use unchanged legacy readout or a fully specified fixed-temperature policy."""
    if "temperature" not in policy:
        return legacy_weights(similarity, policy)
    temperature = float(policy["temperature"])
    if not 0 < temperature <= 2 or int(policy["topk"]) < 1:
        raise ValueError("Invalid explicit retrieval temperature or donor count")
    selected = torch.topk(
        similarity, min(int(policy["topk"]), similarity.shape[1]), dim=1
    )
    return torch.zeros_like(similarity).scatter(
        1, selected.indices, (selected.values / temperature).softmax(dim=1)
    )
