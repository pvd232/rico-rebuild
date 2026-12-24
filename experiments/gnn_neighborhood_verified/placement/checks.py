"""Checks for the v2 training adapter, including gradients on candidate rows."""

import torch

from .neighbors import audit, budget, gradients, objective, targets, unit_rows


def check() -> None:
    torch.manual_seed(356)
    torch.set_num_threads(1)
    y = torch.randn(104, 35)
    ids, p, ties = targets(y)
    x = torch.randn(104, 14, dtype=torch.double)
    w = torch.randn(14, 8, dtype=torch.double, requires_grad=True)
    z = x @ w
    rows = torch.arange(7)
    loss, _ = objective(z, rows, (ids, p, ties))
    v = unit_rows(z)
    dense_target = torch.zeros(104, 104, dtype=torch.double).scatter(1, ids, p.double())
    q = (v @ v.T / 0.1).fill_diagonal_(-1e9)
    dense = -(dense_target * q.log_softmax(1))[rows].sum(1).mean()

    def grad(t: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(t, w, retain_graph=True)[0]

    torch.testing.assert_close(dense, loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad(dense), grad(loss), rtol=1e-12, atol=1e-12)
    dz = torch.autograd.grad(loss, z, retain_graph=True)[0]
    assert dz[7:].norm() > 0
    chunked = torch.stack(
        list((t @ w * s).sum() for t, s in zip(x.split(13), dz.split(13), strict=True))
    ).sum()
    torch.testing.assert_close(grad(chunked), grad(loss), rtol=1e-12, atol=1e-12)
    a, b = (torch.ones(3, requires_grad=True) for _ in range(2))
    params = {"step_weight": a, "core.student.query_projection.weight": b}
    gs = {
        k: gradients(t, params)
        for k, t in {
            "ref": a.sum() + b.sum(),
            "pre": a.sum(),
            "post": a.sum() - b.sum(),
        }.items()
    }
    stats = audit(list(params), gs)
    post = budget(stats, "post", 0.5, 58)
    assert post["conflicts"] == ["query_projection"]
    assert post["weight"] == post["before"] > 0
    stats["query_projection"]["ref_post"] = 1.0
    assert budget(stats, "post", 0.5, 58)["weight"] == post["weight"]
    stats["query_projection"]["ref_post"] = -0.5
    assert budget(stats, "post", 0.5, 58)["conflicts"] == []
    assert 0.124999 < budget(stats, "pre", 0.5, 58)["weight"] <= 0.125
    assert stats["query_projection"]["reached"]["pre"] == 0
    print(
        "PASS: dense, gathered, candidate, chunked VJP, conflict invariance, fixed shares"
    )


if __name__ == "__main__":
    check()
