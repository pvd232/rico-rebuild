"""Query preparation and prediction; independent of Viper orchestration."""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from .graph_neighborhoods import RegulatoryNeighborhoods
from .inputs import ResponseEnvironment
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
        return checkpoint(
            model.shared_decoder, coefficients, activity, use_reentrant=False
        )
    activity = torch.cat(
        [model.activity.forward_with_basis(q, basis) for q in rows.split(128)]
    )
    return model.shared_decoder(coefficients, activity)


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
    queries = env.context["student_features"][split]
    donors = env.context["student_features"]["fit"]
    if model.supervised is not None:
        queries = model.supervised.features(queries, env.offsets[split])
        donors = model.supervised.features(donors, 0)
    if rows is None:
        rows = torch.arange(
            len(env.context["student_features"][split]), device=env.keys.device
        )
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(gene_temperature_multiplier))
        with model.core.reuse_evidence():
            basis = model.activity.gene_basis()
            predictions = []
            for ix in rows.split(128):
                identity = queries[ix]
                query = model.query(
                    identity, prepare(env.episodes, env.episodes.roots[split][ix])
                )
                coefficient, weights = model.retrieve(
                    query,
                    identity,
                    donors,
                    env.keys,
                    env.context["memory"],
                    ix if split == "fit" else None,
                )
                prediction = (
                    program_predict(model, coefficient, ix + env.offsets[split], basis)
                    + env.shifts[split][ix]
                )
                if model.supervised is not None:
                    prediction = model.supervised.correct(
                        prediction, weights, adjusted=adjust_residual
                    )
                predictions.append(prediction)
            return torch.cat(predictions)
    finally:
        model.log_temperature.copy_(saved)
