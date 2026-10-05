"""Query preparation and prediction; independent of Viper orchestration."""

import math

import torch
from torch.utils.checkpoint import checkpoint

TEMPERATURE_MULTIPLIER = 0.975


def prepare(episodes, roots, hidden=None):
    if hidden is not None:
        # The resident core assembles masked packs itself; avoid doing it twice.
        return dict(roots=roots, hidden=hidden, pack_chunk=64)
    return dict(
        roots=roots,
        hidden=hidden,
        pack_chunk=64,
        packs=[episodes.prepare(q, hidden) for q in roots.split(64)],
    )


def program_predict(model, coefficients, rows, basis=None):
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
def coefficient_query(model, env, rows):
    features = env.context["student_features"]["fit"]
    query = model.query(
        features[rows], prepare(env.episodes, env.episodes.roots["fit"][rows])
    )
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
        return model.retrieve(
            query, features[rows], features, env.keys, env.context["memory"], rows
        )[0]
    finally:
        model.log_temperature.copy_(saved)


@torch.no_grad()
def predict_split(model, env, split, rows=None):
    model.eval()
    if rows is None:
        rows = torch.arange(
            len(env.context["student_features"][split]), device=env.keys.device
        )
    saved = model.log_temperature.clone()
    try:
        model.log_temperature.add_(math.log(TEMPERATURE_MULTIPLIER))
        with model.core.reuse_evidence():
            basis = model.activity.gene_basis()
            predictions = []
            for ix in rows.split(128):
                identity = env.context["student_features"][split][ix]
                query = model.query(
                    identity, prepare(env.episodes, env.episodes.roots[split][ix])
                )
                coefficient, _ = model.retrieve(
                    query,
                    identity,
                    env.context["student_features"]["fit"],
                    env.keys,
                    env.context["memory"],
                    ix if split == "fit" else None,
                )
                predictions.append(
                    program_predict(model, coefficient, ix + env.offsets[split], basis)
                    + env.shifts[split][ix]
                )
            return torch.cat(predictions)
    finally:
        model.log_temperature.copy_(saved)
