"""Exercise optimizer, gain accumulation and constraints across an epoch boundary."""

from typing import Any

import torch
from torch import Tensor

from .dose import dose, shadow
from .neighbors import audit, budget, gradients, objective, targets


def exercise(chunk: int) -> list[Tensor]:
    torch.manual_seed(63)
    w = torch.nn.Parameter(torch.randn(11, 8, dtype=torch.float64))
    gain = torch.nn.Parameter(torch.tensor(0.125, dtype=torch.float64))
    opt = torch.optim.AdamW([w], lr=0.001, foreach=False)
    gain_opt = torch.optim.Adam([gain], lr=0.05)
    x = torch.randn(104, 11, dtype=torch.float64)
    target = targets(torch.randn(104, 22))
    params = {"step_weight": w, "gain": gain}
    result = []
    for epoch in range(2):
        acc = torch.zeros_like(gain)
        history = []
        for rows in torch.arange(104).split(35):
            opt.zero_grad(set_to_none=True)
            gain_opt.zero_grad(set_to_none=True)
            z = torch.cat([v @ w for v in x.split(chunk)])
            loss = objective(z, rows, target)[0]
            base = (z[rows].square().mean() + gain * (1 + rows[0].item())) * 8
            grads = {
                k: gradients(v, params) for k, v in dict(ref=base, pre=loss).items()
            }
            stats = audit(list(params), grads)
            h = budget(stats, "pre", 1.0, 58 + epoch)
            if h["weight"] <= 0:
                raise ValueError("fixture must exercise an active auxiliary")
            clone = shadow(base, params, opt)
            (base + h["weight"] * loss).backward()
            assert gain.grad is not None and w.grad is not None
            history.append(len(rows) * gain.grad.detach().clone())
            acc.add_(gain.grad.detach(), alpha=len(rows))
            result.extend(
                [loss.detach(), w.grad.detach().clone(), w.new_tensor(h["weight"])]
            )
            norm = torch.nn.utils.clip_grad_norm_(
                [w, gain], 5.0, error_if_nonfinite=True
            )
            assert norm > 5
            opt.step()
            assert not torch.equal(w, clone["step_weight"])
            with torch.no_grad():
                w[0].zero_()
            result.extend([norm, w.detach().clone()])
        torch.testing.assert_close(acc, torch.stack(history).sum())
        gain.grad = acc / 104
        torch.nn.utils.clip_grad_norm_([gain], 5.0, error_if_nonfinite=True)
        gain_opt.step()
        result.append(gain.detach().clone())
    return result


def check() -> None:
    torch.set_num_threads(1)
    for a, b in zip(exercise(104), exercise(13), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
    gs: dict[str, Any] = {
        k: {"step_weight": torch.tensor(v)}
        for k, v in dict(ref=[1.0, 0.0], pre=[0.0, 1.0], post=[0.0, -1.0]).items()
    }
    stats = audit(["step_weight"], gs)
    branches = {k: budget(stats, k, 0.5, 58) for k in ("pre", "post")}
    d = dose(stats, branches, gs)["W"]
    assert d["net"] == 0 and 0.24999 < d["gross"] <= 0.25
    print("PASS chunked update, gain boundary, constraint, cancellation")


if __name__ == "__main__":
    check()
