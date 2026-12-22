"""Supervise the production retrieval probabilities conditional on visible FIT donors."""

import math
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from .contracts import Environment, Student


def visible_loss(
    model: Student,
    env: Environment,
    rows: Tensor,
    hidden: Tensor,
    target: tuple[Tensor, Tensor, int],
    record: dict[str, Any],
) -> Tensor:
    inference = import_module("rico.domain.mil.inference")
    retrieve = import_module(
        "rico.domain.mil.retrieval"
    ).PriorWeightedDonorRetrieval.retrieve
    fit = inference.steps.features(model, env, "fit")
    ep = env.episodes
    assert ep is model.core.episode and hidden[rows].all() and int(hidden.sum()) == 341
    graph = inference.prepare(ep, ep.roots["fit"][rows], hidden)
    assert "packs" not in graph and graph["hidden"] is hidden
    query = model.query(fit[rows], graph)
    # Reproduce adjusted inference without modifying the trainable temperature.
    scorer = SimpleNamespace(
        embed=model.embed,
        log_temperature=model.log_temperature
        + math.log(inference.TEMPERATURE_MULTIPLIER),
    )
    keys = env.keys.detach()
    _, q = retrieve(
        scorer, query, fit[rows], fit, keys, keys.new_zeros((len(fit), 1)), rows, hidden
    )
    ids, probabilities, _ = target
    indices = ids[rows]
    eligible = ~hidden[indices]
    p = probabilities[rows] * eligible
    mass = p.sum(1, True)
    support = q.gather(1, indices).masked_fill(~eligible, 1.0)
    with torch.no_grad():
        assert q.shape == (len(rows), 1703) and not q[:, hidden].count_nonzero()
        assert torch.allclose(q.sum(1), torch.ones_like(q[:, 0]), atol=1e-6, rtol=0)
        assert (mass > 0).all() and (support > 0).all()
        if record["step"] == 45:
            logits = model.embed(query, fit[rows]) @ model.embed(keys, fit).T
            check = (logits[:, ~hidden] / scorer.log_temperature.exp()).softmax(1)
            torch.testing.assert_close(q[:, ~hidden], check, rtol=1e-5, atol=1e-7)
            record["max_error"] = float((q[:, ~hidden] - check).abs().max())
        record["visible"] = dict(
            donors=int((~hidden).sum()),
            masked_max=float(q[:, hidden].max()),
            retained=int(eligible.sum()),
            min_support=int(eligible.sum(1).min()),
            mass=float(mass.mean()),
            target_probability=float((q.gather(1, indices) * eligible).sum(1).mean()),
        )
    return -((p / mass) * support.log()).sum(1).mean()
