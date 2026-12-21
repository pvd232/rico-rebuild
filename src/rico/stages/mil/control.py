"""Frozen control-predictor inference as a declared reusable representation stage."""

from __future__ import annotations

import numpy as np
import torch
from viper.config import EmbedConfig
from viper.stages import StageContext, embed

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig, _DistributionMLP
from rico.domain.mil.inputs import load_tensor_input, read_manifest
from rico.domain.mil.serialization import save_tensor_file


@embed(config=EmbedConfig)
def predict_control_state(context: StageContext[EmbedConfig]) -> None:
    """Validate MLP replay within float32 rounding and retain frozen controls.

    Preserve the saved standardized values after checking the predictor so
    serialization and CUDA rounding cannot change the prepared training inputs.
    """
    manifest = read_manifest(context.input_file("manifest"))
    payload = load_tensor_input(
        "response_data", context.input_file("response_data"), manifest
    )
    state = load_tensor_input("dependency", context.input_file("dependency"), manifest)
    weights = {
        k.removeprefix("mlp."): torch.as_tensor(v, device="cuda")
        for k, v in state["control_model"].items()
    }
    # Only linear layers have a matrix weight. LayerNorm uses a vector.
    linear = [v for v in weights.values() if v.ndim == 2]
    config = Ctrl19HoldoutConfig(
        device="cuda",
        refit_scope="fit_only",
        clusters=state["control"]["fit"].shape[1],
        hidden_width=weights["layers.0.weight"].shape[0],
        hidden_depth=len(linear) - 1,
    )
    model = _DistributionMLP(state["control_family"].shape[1], config).cuda()
    model.load_state_dict(weights, strict=True)
    model.eval()
    with torch.no_grad():
        probabilities = {
            split: model(state["control_family"][rows])
            .softmax(1)
            .cpu()
            .numpy()
            .astype(np.float32)
            for split, rows in payload["data"]["split_rows"].items()
        }
    mean, scale = (
        probabilities["fit"].mean(0),
        np.maximum(probabilities["fit"].std(0), 1e-6),
    )
    controls = {
        s: torch.as_tensor((p - mean) / scale, device="cuda")
        for s, p in probabilities.items()
    }
    for split, value in controls.items():
        try:
            torch.testing.assert_close(value, state["control"][split])
        except AssertionError as error:
            raise ValueError(
                "Frozen control predictor replay differs: " + split
            ) from error
    save_tensor_file(
        context.outputs["control_components"],
        dict(
            control=state["control"],
            shift=state["shift"],
            control_family=state["control_family"],
        ),
    )
