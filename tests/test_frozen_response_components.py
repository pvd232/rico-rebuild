"""Keep frozen coordinates unchanged when replay differs only in float32 rounding."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch.nn import functional as F
from viper.config import EmbedConfig
from viper.stages import StageContext

from rico.stages.mil import control, response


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
            input_file={
                name: tmp_path for name in ("manifest", "response_data", "dependency")
            }.__getitem__,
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


@pytest.mark.parametrize("difference", [1e-7, 0.1])
def test_control_replay_preserves_frozen_values_and_rejects_changed_predictor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: float
) -> None:
    """Exercise the GPU stage on a CPU identity predictor with a known perturbation."""
    family = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    probabilities = family.softmax(1).numpy()
    normalized = torch.from_numpy(
        (probabilities - probabilities.mean(0)) / probabilities.std(0)
    )
    frozen = normalized + difference
    state = {
        "control_family": family,
        "control_model": {},
        "control": {"fit": frozen},
        "shift": {"fit": torch.zeros(2)},
    }
    original_as_tensor = torch.as_tensor

    def cpu_tensor(value: object, **kwargs: object) -> torch.Tensor:
        return original_as_tensor(value)

    monkeypatch.setattr(control, "_DistributionMLP", lambda *args: torch.nn.Identity())
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch, "as_tensor", cpu_tensor)
    monkeypatch.setattr(control, "read_manifest", lambda path: {})
    monkeypatch.setattr(
        control,
        "load_tensor_input",
        lambda name, *args: (
            {"data": {"split_rows": {"fit": torch.arange(2)}}}
            if name == "response_data"
            else state
        ),
    )
    destination = tmp_path / "control.pt"
    context = cast(
        StageContext[EmbedConfig],
        SimpleNamespace(
            input_file={
                name: tmp_path for name in ("manifest", "response_data", "dependency")
            }.__getitem__,
            outputs={"control_components": destination},
        ),
    )
    if difference == 0.1:
        with pytest.raises(
            ValueError, match="Frozen control predictor replay differs: fit"
        ):
            control.predict_control_state(context)
        assert not destination.exists()
    else:
        control.predict_control_state(context)
        saved = torch.load(destination, weights_only=True)
        assert torch.equal(saved["control"]["fit"], frozen)
        assert not torch.equal(saved["control"]["fit"], normalized)
