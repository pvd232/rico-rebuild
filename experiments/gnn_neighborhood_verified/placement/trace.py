"""Observe the production predict_split call without changing its calculation."""

import math
from collections.abc import Callable
from types import ModuleType
from unittest.mock import patch

import torch
from torch import Tensor

from .contracts import Environment, Student


@torch.no_grad()
def trace(
    model: Student,
    env: Environment,
    inference: ModuleType,
    adjust: Callable[..., Tensor],
    direct: Tensor,
    expected: Tensor,
) -> dict[str, Tensor]:
    temp = model.log_temperature.clone()
    if inference.TEMPERATURE_MULTIPLIER != 0.975:
        raise ValueError("temperature drift")
    retrieve = model.retrieve
    saved = {}

    def tap(
        q: Tensor,
        x: Tensor,
        fit: Tensor,
        keys: Tensor,
        memory: Tensor,
        idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if idx is not None or q.shape != (82, 128):
            raise ValueError("expected TUNE batch")
        torch.testing.assert_close(
            model.log_temperature, temp + math.log(0.975), rtol=0, atol=0
        )
        similarity = model.embed(q, x) @ model.embed(keys, fit).T
        retrieved, w = retrieve(q, x, fit, keys, memory, idx)
        torch.testing.assert_close(
            w, (similarity / model.log_temperature.exp()).softmax(1), rtol=0, atol=0
        )
        saved.update(
            query=q,
            similarity=similarity,
            weights=w,
            adjusted_weights=adjust(w, direct, "reliability"),
        )
        return retrieved, w

    with patch.object(model, "retrieve", tap):
        raw = inference.predict_split(model, env, "tune")
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    torch.testing.assert_close(model.log_temperature, temp, rtol=0, atol=0)
    features = inference.steps.features
    fit = features(model, env, "fit")
    projected = model.step_x @ model.step_weight
    bank = model.query(fit, env.context["graph"]["fit"])

    def cos(x: Tensor, y: Tensor) -> Tensor:
        z = (y - y.mean(0)) / y.std(0, unbiased=False).clamp_min(1e-6)
        u = (x - y.mean(0)) / y.std(0, unbiased=False).clamp_min(1e-6)
        return (
            torch.nn.functional.normalize(u, dim=1)
            @ torch.nn.functional.normalize(z, dim=1).T
        )

    saved["pre"] = cos(projected[1703:1785], projected[:1703])
    saved["post"] = cos(saved.pop("query"), bank)
    truth = (
        torch.nn.functional.normalize(env.targets["tune"], dim=1)
        @ torch.nn.functional.normalize(env.targets["fit"], dim=1).T
    )
    ids = truth.argsort(dim=1, descending=True, stable=True)[:, :96]
    saved["targets"] = ids
    for k in ("pre", "post", "similarity", "adjusted_weights"):
        v = saved[k]
        w = (
            (v / 0.1).softmax(1)
            if k in ("pre", "post")
            else saved["weights" if k == "similarity" else k]
        )
        order = v.argsort(dim=1, descending=True, stable=True)
        top = order[:, :16]
        rank = v.gather(1, order[:, 15:17])
        saved[k + "_ties"] = rank[:, 0] == rank[:, 1]
        saved[k + "_top"] = top
        saved[k + "_mass"] = w.gather(1, ids).sum(1)
        hit = (top[:, None, :, None] == ids[None, :, None, :]).any(-1).sum(-1)
        saved[k + "_hits"] = hit.diag()
        saved[k + "_null_sum"] = hit.sum(1) - hit.diag()
    return saved
