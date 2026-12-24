"""Native inference for G's response-initialized 256-coordinate student."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from rico.files import FileSource, open_binary

from .config import ModelConfig
from .context import configure_context
from .decoder import FixedBasisDecoder
from .graph_encoder import RegulatoryGraphEncoder
from .inference import TEMPERATURE_MULTIPLIER, prepare, program_predict
from .inputs import (
    PreparedResponseData,
    ResponseEnvironment,
    load_response_data,
    read_manifest,
)
from .programs import program_encoder
from .query import QueryBackbone
from .retrieval import PriorWeightedDonorRetrieval
from .serialization import file_sha256, load_tensor_file, seed_all


def student_identity(annotations: Tensor, projection: Tensor, fit: Tensor) -> Tensor:
    """Restore the trained projection using FIT statistics at both scaling steps."""
    x = annotations.double()
    sd = x[fit].std(0, unbiased=False)
    floor = (0.01 * sd.square().mean().sqrt()).clamp_min(1e-6)
    x = (x - x[fit].mean(0)) / sd.clamp_min(floor)
    x -= x[fit].mean(0)
    inactive = x[fit].abs().amax(0) == 0
    if projection[inactive].count_nonzero():
        raise ValueError("G projection uses annotations absent from FIT")
    x[:, inactive] = 0
    z = (x / math.sqrt(x.shape[1])).float() @ projection
    return (z - z[fit].mean(0)) / z[fit].std(0, unbiased=False).clamp_min(1e-6)


def residual_bank(responses: Tensor, basis: Tensor) -> Tensor:
    """Remove the linear decoder subspace from measured FIT responses."""
    q, r = torch.linalg.qr(basis.double(), mode="reduced")
    if torch.linalg.matrix_rank(r) != basis.shape[1]:
        raise ValueError("G response basis is rank deficient")
    y = responses.double()
    return (y - (y @ q) @ q.T).to(basis.dtype)


def correct(base: Tensor, weights: Tensor, reliability: Tensor, bank: Tensor) -> Tensor:
    """Apply reliability only to the residual correction, preserving donor exclusions."""
    adjusted = weights * reliability.reshape(1, -1)
    adjusted = adjusted / adjusted.sum(1, keepdim=True)
    return base + 0.75 * (adjusted @ bank)


def restore(
    data: PreparedResponseData, checkpoint: dict[str, Any], annotations: Tensor
) -> tuple[PriorWeightedDonorRetrieval, ResponseEnvironment]:
    """Bind the student to corrected STRING features and rebuild learned graph proxies."""
    state = checkpoint["dependency"].copy()
    weights = checkpoint["model"]
    architecture = ModelConfig(**checkpoint["architecture"])
    architecture.validate(checkpoint["program_rank"], checkpoint["propagation_depth"])
    if data.identity.shape != (2057, 112) or annotations.shape != (2057, 6766):
        raise ValueError("G requires corrected STRING112 and 6,766 annotation columns")
    if weights["step_weight"].shape != (6766, 256) or weights["step_head"].shape != (
        128,
        5000,
    ):
        raise ValueError("Unexpected G projection or reconstruction head")
    if any(v.count_nonzero() for v in state["shift"].values()):
        raise ValueError("G requires zero expression shifts")
    # The teacher retains its original coordinates. The saved projection is fixed
    # during inference, so graph donor rankings need computing only once.
    student = student_identity(
        annotations, weights["step_weight"], data.split_rows["fit"]
    )
    state.update(student_family=student, proxy_family=student)
    data.identity = torch.cat((state["family"], data.identity), 1)
    data.prepared_proxy_geometry = None
    env = data.environment(state)
    core = RegulatoryGraphEncoder(
        QueryBackbone(env.layout, device=env.keys.device),
        env.episodes,
        checkpoint["seed"],
        "regulatory",
        64,
        0.05,
        cis_gate="learned",
    )
    configure_context(core, architecture.ag_context)
    core.active[0] = False
    model = PriorWeightedDonorRetrieval(core)
    model.shared_decoder = FixedBasisDecoder(
        state["basis"], architecture.program_fields
    )
    model.activity = program_encoder(
        env.mechanism_graph,
        state["basis"],
        checkpoint["program_rank"],
        architecture,
        query_width=model.response_width,
        depth=checkpoint["propagation_depth"],
    )
    for name in ("step_weight", "step_head"):
        model.register_parameter(name, nn.Parameter(torch.empty_like(weights[name])))
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, env


@torch.no_grad()
def predict_g(
    files: Mapping[str, FileSource],
    split: str,
    *,
    seed: int,
    epoch: int,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Predict an ordered evaluation split using only the locked model and FIT assets."""
    if split not in ("tune", "hold"):
        raise ValueError("Select tune or hold")
    ck = load_tensor_file(files["checkpoint"], device=device)
    if ck["epoch"] != epoch or ck["seed"] != seed:
        raise ValueError("Checkpoint seed or epoch differs from the registered G model")
    if ck["schema_version"] != 3 or ck["input_manifest_sha256"] != file_sha256(
        files["manifest"]
    ):
        raise ValueError("G checkpoint and input manifest differ")
    seed_all(ck["seed"])
    data = load_response_data(
        files["response_data"], read_manifest(files["manifest"]), device=device
    )
    with (
        open_binary(files["annotations"]) as stream,
        np.load(stream, allow_pickle=False) as priors,
    ):
        annotations = torch.as_tensor(priors["modern_annotations"], device=device)
    with (
        open_binary(files["reliability"]) as stream,
        np.load(stream, allow_pickle=False) as noise,
    ):
        np.testing.assert_array_equal(noise["perts"], data.perturbations["fit"])
        reliability = torch.as_tensor(noise["weight"], device=device)
    if (
        reliability.numel() != 1703
        or not ((reliability >= 0.05) & (reliability <= 1)).all()
    ):
        raise ValueError("Invalid FIT donor reliability")
    model, env = restore(data, ck, annotations)
    bank = residual_bank(data.fit_truth, env.context["decoder"])
    model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
    features = env.context["student_features"]
    predictions = []
    with model.core.reuse_evidence():
        basis = model.activity.gene_basis()
        for rows in torch.arange(len(features[split]), device=device).split(128):
            identity = features[split][rows]
            graph = prepare(env.episodes, env.episodes.roots[split][rows])
            query = model.query(identity, graph)
            coefficients, weights = model.retrieve(
                query, identity, features["fit"], env.keys, env.context["memory"]
            )
            base = program_predict(
                model, coefficients, rows + env.offsets[split], basis, query=query
            )
            predictions.append(correct(base, weights, reliability, bank))
    prediction = torch.cat(predictions).cpu().numpy()
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite G prediction")
    return dict(
        prediction=prediction,
        perts=np.asarray(data.perturbations[split]),
        genes=np.asarray(data.gene_ids),
    )
