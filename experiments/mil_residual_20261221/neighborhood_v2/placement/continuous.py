"""Per-block post-graph coefficients and pre-clip gradient accounting."""

import math
import struct
from fractions import Fraction
from typing import Any

import torch
from torch import Tensor

from .neighbors import block


def coefficient(r: float, g: float, cosine: float, offer: float) -> tuple[float, bool]:
    """Largest binary32 scalar within the real budget on recorded inputs."""
    if (
        not all(map(math.isfinite, (r, g, cosine, offer)))
        or min(r, g, offer) < 0
        or abs(cosine) > 1.000001
    ):
        raise ArithmeticError("invalid gradient summary")
    cap = Fraction(offer)
    if g:
        cap = min(cap, Fraction(r) / (4 * Fraction(g)))
        if cosine < 0:
            cap = min(cap, Fraction(r) / (-8 * Fraction(g) * Fraction(cosine)))
    bits = struct.unpack(">I", struct.pack(">f", float(cap)))[0]
    value = struct.unpack(">f", struct.pack(">I", bits))[0]
    if Fraction(value) > cap:
        value = struct.unpack(">f", struct.pack(">I", bits - 1))[0]
    return value, cap < Fraction(offer)


def allocate(stats: dict[str, Any], offer: float) -> tuple[dict[str, float], list[str]]:
    weights = {}
    reduced = []
    for name, s in stats.items():
        c, cut = coefficient(s["ref"], s["post"], s["ref_post"], offer)
        weights[name] = c
        if cut:
            reduced.append(name)
    return weights, reduced


@torch.no_grad()
def apply(
    params: dict[str, Any], grads: dict[str, Any], stats: dict[str, Any], offer: float
) -> dict[str, Any]:
    weights, reduced = allocate(stats, offer)
    checks: list[Tensor] = []
    observed: dict[str, list[Tensor]] = {}
    for key, p in params.items():
        group = block(key)
        g = grads["post"][key]
        ref = grads["ref"][key]
        if g is None:
            if ref is not None:
                z = ref.new_zeros((), dtype=torch.double)
                observed.setdefault(group, []).append(
                    torch.stack([ref.double().square().sum(), z, z])
                )
            continue
        if g.dtype != torch.float32:
            raise TypeError(key)
        w = weights[group]
        original = p.grad if p.grad is not None else torch.zeros_like(p)
        contribution = g * w
        expected = original + contribution
        if w:
            if p.grad is None:
                p.grad = contribution
            else:
                p.grad.add_(contribution)
        actual = p.grad if p.grad is not None else original
        checks.append((expected == actual).all() & torch.isfinite(actual).all())
        a = contribution.double()
        x = ref.double() if ref is not None else torch.zeros_like(a)
        observed.setdefault(group, []).append(
            torch.stack([x.square().sum(), a.square().sum(), (x * a).sum()])
        )
    if (
        not checks
        or not bool(torch.stack(checks).all())
        or observed.keys() != stats.keys()
    ):
        raise ArithmeticError("gradient delivery")
    moments = torch.stack(
        [torch.stack(rows).sum(0) for rows in observed.values()]
    ).tolist()
    for name, (rr, aa, ra) in zip(observed, moments, strict=True):
        if not (
            math.isfinite(rr + aa + ra)
            and 16 * aa <= (1 + 1e-5) * rr
            and 8 * ra >= -(1 + 1e-5) * rr
        ):
            raise ArithmeticError((name, rr, aa, ra))
    return dict(
        policy="continuous",
        before=offer,
        weight=max(weights.values()),
        weights=weights,
        reduced=reduced,
        veto=[] if any(weights.values()) else ["zero offer"],
        delivered=len(checks),
        moments=dict(zip(observed, moments, strict=True)),
    )


def fixture() -> None:
    assert coefficient(1, 1, -1, 0.25) == (0.125, True)
    assert coefficient(1, 1, -0.5, 0.25) == (0.25, False)
    assert coefficient(0, 1, 0, 0.25) == (0, True)
    assert coefficient(0, 0, 0, 0.25) == (0.25, False)
    for x in [math.nan, math.inf]:
        try:
            coefficient(x, 1, 0, 0.1)
        except ArithmeticError:
            continue
        raise RuntimeError("nonfinite accepted")
    p = torch.nn.Parameter(torch.tensor([1.0]))
    q = torch.nn.Parameter(torch.tensor([1.0]))
    p.grad = torch.tensor([3.0])
    q.grad = torch.tensor([-7.0])
    params = {"step_weight": p, "core.layers.0.x": q}
    refs = {k: torch.ones(1) for k in params}
    post = {k: (-v if k == "step_weight" else v) for k, v in refs.items()}
    stats = {block(k): dict(ref=1, post=1, ref_post=v.item()) for k, v in post.items()}
    result = apply(params, dict(ref=refs, post=post), stats, 0.25)
    assert (
        result["reduced"] == ["W"] and p.grad.item() == 2.875 and q.grad.item() == -6.75
    )
    print("ROUTING_OK")


if __name__ == "__main__":
    fixture()
