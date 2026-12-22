"""Exercise both masked seed paths on the actual trained two-layer student."""

import json
import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from .contracts import Environment, Student
from .neighbors import audit, gradients, objective, post, sha, targets


@torch.enable_grad()
def check(model: Student, env: Environment) -> dict[str, Any]:
    ep = model.core.episode
    assert not model.core.active[0] and all(model.core.active[1:])
    assert len(model.core.layers) == 2 and model.core.graph_input.weight.norm() > 0
    device = ep.values.device
    gen = torch.Generator(device=device).manual_seed(123464 + 29 + 4)
    rows = torch.randperm(1703, device=device, generator=gen).split(128)[2]
    gen.manual_seed(123464 + 7441 + 4)
    order = torch.randperm(
        1703,
        device=device,
        generator=torch.Generator(device=device).manual_seed(123464 + 29 + 4),
    )
    hidden = torch.zeros(1703, device=device, dtype=torch.bool)
    for batch in order.split(128)[:3]:
        hidden = ep.hide(batch, gen)
    assert hidden[rows].all() and hidden.sum() == 341
    truth = torch.load(
        "work/sensitivity/independent/response_data.pt",
        mmap=True,
        map_location="cpu",
        weights_only=True,
    )["data"]["fit_truth"].to(device)
    target = targets(truth)
    del truth
    params = {
        k: p
        for k, p in model.named_parameters()
        if p.requires_grad and (k.startswith("core.") or k == "step_weight")
    }
    original = ep.values
    changed = original.clone()
    changed[hidden] = (
        torch.arange(341, device=device, dtype=changed.dtype)[:, None] + 1000
    )
    visible = original.clone()
    visible[~hidden] += 7
    raw = ep.prepare
    original_chunk = model.core.chunk
    report: dict[str, Any] = dict(
        steps=45,
        roots=1703,
        hidden=int(hidden.sum()),
        mask=sha(hidden),
        target=sha(target[0]),
        ties=target[2],
        cases=[],
    )

    def run(
        seed: torch.Tensor, proxy: torch.Tensor, chunk: int, cold: bool
    ) -> tuple[Any, ...]:
        if cold:
            ep.cache.clear()
        model.core.chunk = chunk

        def prepare(
            roots: torch.Tensor, h: torch.Tensor, values: object
        ) -> dict[str, Any]:
            assert h is hidden and values is None
            return raw(roots, h, seed)

        with patch.object(ep, "values", proxy), patch.object(ep, "prepare", prepare):
            z = post(model, env, hidden)
            loss, logits = objective(z, rows, target)
            g = gradients(loss, params)
            assert torch.isfinite(loss)
            return z.detach(), logits.detach(), g, float(loss.detach())

    for chunk in [original_chunk, 37]:
        z, q, g, loss = run(original, original, chunk, True)
        norms = audit(list(params), {"post": g})
        for key in [
            "W",
            "body",
            "query_projection",
            "graph_input",
            "layers.0",
            "layers.1",
        ]:
            assert norms[key]["post"] > 0, key
        print("BASE", chunk, loss, flush=True)
        for tag, seed, proxy, cold in [
            ("seed", changed, original, False),
            ("proxy", original, changed, True),
            ("both", changed, changed, False),
        ]:
            zz, qq, gg, _ = run(seed, proxy, chunk, cold)
            assert torch.equal(zz, z) and torch.equal(qq, q), tag
            for k, v in g.items():
                assert gg[k] is None if v is None else torch.equal(gg[k], v), (tag, k)
            report["cases"].append(
                dict(
                    chunk=chunk,
                    path=tag,
                    cold=cold,
                    query=sha(z),
                    logits=sha(q),
                    norms=norms,
                    exact=True,
                )
            )
            print("PASS", tag, chunk, flush=True)
        if chunk == original_chunk:
            zz, _, _, _ = run(visible, visible, chunk, True)
            report["visible_max_abs"] = float((zz - z).abs().max())
            assert report["visible_max_abs"] > 0
    _additional(model, env, hidden, original, z, run, report)
    model.core.chunk = original_chunk
    report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return report


def _additional(
    model: Student,
    env: Environment,
    hidden: torch.Tensor,
    original: torch.Tensor,
    z: torch.Tensor,
    run: Callable[..., tuple[Any, ...]],
    report: dict[str, Any],
) -> None:
    ep = env.episodes
    # A visible candidate's own outcome must be excluded before FIT normalization.
    root = int(torch.where(~hidden)[0][0])
    own = original.clone()
    own[root] += 1000
    for source, proxy in [(own, original), (original, own), (own, own)]:
        trial = run(source, proxy, 37, False)[0]
        torch.testing.assert_close(trial[root], z[root], atol=0, rtol=0)
    report["root_checked"] = root
    # Changing the hidden set must invalidate donor choices, even in a warm cache.
    first = int(torch.where(hidden)[0][0])
    other = hidden.clone()
    other[first], other[root] = False, True
    with torch.no_grad():
        # Compare cache effects within the same execution mode. The checkpointed
        # training path and the inference path can use different CUDA kernels.
        baseline = post(model, env, hidden)
        ep.cache.clear()
        torch.testing.assert_close(post(model, env, hidden), baseline, atol=0, rtol=0)
        report["mode_max_abs"] = float((baseline - z).abs().max())
        warm = post(model, env, other)
        ep.cache.clear()
        cold = post(model, env, other)
        torch.testing.assert_close(warm, cold, atol=0, rtol=0)
        if torch.equal(baseline, warm):
            raise ValueError("unchanged query bank after changing mask")
        old = model.step_weight.detach().clone()
        try:
            model.step_weight[:, 0].zero_()
            warm_w = post(model, env, other)
            ep.cache.clear()
            cold_w = post(model, env, other)
            torch.testing.assert_close(warm_w, cold_w, atol=0, rtol=0)
            if torch.equal(warm_w, warm):
                raise ValueError("unchanged query bank after changing projection")
        finally:
            model.step_weight.copy_(old)
        # Restore current similarities.
        restored = post(model, env, hidden)
        torch.testing.assert_close(restored, baseline, atol=0, rtol=0)
        report["swapped_mask"] = sha(other)
        report["projection_cache_checked"] = True
    train_restored = run(original, original, 37, False)[0]
    torch.testing.assert_close(train_restored, z, atol=0, rtol=0)
    report["training_restored_exact"] = True


def main() -> None:
    predict = import_module("arm.predict")

    class Done(Exception):
        pass

    def probe(
        model: Student, env: Environment, *args: object, **kwargs: object
    ) -> None:
        result = check(model, env)
        Path("sentinel.json").write_text(json.dumps(result, indent=2))
        print("SENTINEL_OK", result["visible_max_abs"], result["peak_gib"])
        raise Done

    try:
        with patch.object(predict.inference, "predict_split", probe):
            predict.replay()
    except Done:
        return
    raise RuntimeError(sys.argv)


if __name__ == "__main__":
    main()
