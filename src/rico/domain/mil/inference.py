"""Query preparation and prediction; independent of Viper orchestration."""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from .graph_neighborhoods import RegulatoryNeighborhoods
from .inputs import ResponseEnvironment
from .learned_identity import identity_view
from .response64 import correct
from .retrieval import PriorWeightedDonorRetrieval
from .settings import TEMPERATURE_MULTIPLIER as TEMPERATURE_MULTIPLIER
from .tensors import GraphDescriptor


def prepare(
    episodes: RegulatoryNeighborhoods,
    roots: torch.Tensor,
    hidden: torch.Tensor | None = None,
) -> GraphDescriptor:
    if hidden is not None:
        # The resident core assembles masked packs itself; avoid doing it twice.
        return GraphDescriptor(roots=roots, hidden=hidden, pack_chunk=64)
    return GraphDescriptor(
        roots=roots,
        hidden=hidden,
        pack_chunk=64,
        packs=[episodes.prepare(q, hidden) for q in roots.split(64)],
    )


def program_predict(
    model: PriorWeightedDonorRetrieval,
    coefficients: torch.Tensor,
    rows: torch.Tensor,
    basis: torch.Tensor | None = None,
    *,
    query: torch.Tensor | None = None,
) -> torch.Tensor:
    basis = model.activity.gene_basis() if basis is None else basis
    if torch.is_grad_enabled():
        activity = torch.cat(
            [
                checkpoint(
                    model.activity.forward_with_basis, q, basis, use_reentrant=False
                )
                for q in rows.split(32)
            ]
        )
    else:
        activity = torch.cat(
            [model.activity.forward_with_basis(q, basis) for q in rows.split(128)]
        )
    logits = model.activity.gate_logits(query)
    if model.activity.routing == "historical_sigmoid":
        if logits is None:
            raise ValueError("Historical P7 requires sigmoid gate logits")
        activity = activity * logits.sigmoid()[:, None, :]
        logits = None
    if torch.is_grad_enabled():
        if logits is None:
            return checkpoint(
                model.shared_decoder, coefficients, activity, use_reentrant=False
            )
        return checkpoint(
            model.shared_decoder,
            coefficients,
            activity,
            gate_logits=logits,
            use_reentrant=False,
        )
    return model.shared_decoder(coefficients, activity, gate_logits=logits)


@torch.no_grad()
def coefficient_query(
    model: PriorWeightedDonorRetrieval,
    env: ResponseEnvironment,
    rows: torch.Tensor,
    *,
    gene_temperature_multiplier: float = TEMPERATURE_MULTIPLIER,
) -> torch.Tensor:
    features = env.context["student_features"]["fit"]
    query = model.query(
        features[rows], prepare(env.episodes, env.episodes.roots["fit"][rows])
    )
    if model.coefficient_head is not None:
        return model.coefficient_head(query)
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(gene_temperature_multiplier))
        return model.retrieve(
            query, features[rows], features, env.keys, env.context["memory"], rows
        )[0]
    finally:
        model.log_temperature.copy_(saved)


@torch.no_grad()
def predict_split(
    model: PriorWeightedDonorRetrieval,
    env: ResponseEnvironment,
    split: str,
    rows: torch.Tensor | None = None,
    *,
    adjust_residual: bool = False,
    gene_temperature_multiplier: float = TEMPERATURE_MULTIPLIER,
) -> torch.Tensor:
    model.eval()
    if rows is None:
        rows = torch.arange(
            len(env.context["student_features"][split]), device=env.keys.device
        )
    view = identity_view(model.learned_identity, env)
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(gene_temperature_multiplier))
        with model.core.reuse_evidence():
            basis = model.activity.gene_basis()
            predictions = []
            for ix in rows.split(128):
                identity = view.features[split][ix]
                query = model.query(
                    identity,
                    view.graph(prepare(env.episodes, env.episodes.roots[split][ix])),
                )
                if model.coefficient_head is None:
                    coefficient, weights = model.retrieve(
                        query,
                        identity,
                        view.features["fit"],
                        env.keys,
                        env.context["memory"],
                        ix if split == "fit" else None,
                    )
                else:
                    coefficient, weights = model.coefficient_head(query), None
                prediction = (
                    program_predict(
                        model, coefficient, ix + env.offsets[split], basis, query=query
                    )
                    + env.shifts[split][ix]
                )
                predictions.append(
                    prediction
                    if weights is None
                    else correct(
                        prediction,
                        weights,
                        env.context.get("off_basis"),
                        adjusted=adjust_residual,
                    )
                )
            return torch.cat(predictions)
    finally:
        model.log_temperature.copy_(saved)
