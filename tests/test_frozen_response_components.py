"""Keep frozen coordinates unchanged when replay differs only in float32 rounding."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch.nn import functional as F
from viper.config import EmbedConfig
from viper.stages import StageContext

from rico.stages.mil import response


@pytest.mark.parametrize("difference", [1e-7, 0.1])
def test_response_replay_preserves_frozen_values_and_rejects_changed_transform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: float
) -> None:
    """Accept rounding without replacing saved values; reject a material discrepancy."""
    memory = torch.eye(2)
    standardized = (memory - 0.5) / 0.5
    state = {
        "encoder": torch.eye(2),
        "family_frame": {"mean": torch.zeros(2), "projection": torch.eye(2)},
        "response_frame": {"mean": torch.zeros(2), "projection": torch.eye(2)},
        "anchor_frame": {"mean": torch.zeros(2), "projection": torch.eye(2)},
        "memory": memory + difference,
        "memory_mean": torch.full((2,), 0.5),
        "memory_std": torch.full((2,), 0.5),
        "family_target": memory,
        "response_target": memory,
        "anchor_target": standardized,
        "anchors": F.normalize(F.pad(standardized, (0, 126)), dim=1),
        "graph_values": F.pad(standardized, (0, 62)),
    }
    monkeypatch.setattr(response, "read_manifest", lambda path: {})
    monkeypatch.setattr(
        response,
        "load_response_data",
        lambda path, manifest: SimpleNamespace(response_deltas=memory),
    )
    monkeypatch.setattr(response, "load_tensor_input", lambda *args: state)
    destination = tmp_path / "components.pt"
    context = cast(
        StageContext[EmbedConfig],
        SimpleNamespace(
            inputs={
                name: tmp_path for name in ("manifest", "response_data", "dependency")
            },
            outputs={"response_components": destination},
        ),
    )
    if difference == 0.1:
        with pytest.raises(
            ValueError, match="Frozen response transform differs: memory"
        ):
            response.response_coordinates(context)
        assert not destination.exists()
    else:
        response.response_coordinates(context)
        saved = torch.load(destination, weights_only=True)
        assert torch.equal(saved["memory"], state["memory"])
        assert not torch.equal(saved["memory"], memory)
