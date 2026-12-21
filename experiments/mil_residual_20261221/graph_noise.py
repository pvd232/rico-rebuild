"""Estimate the sampling variance of each FIT donor mean outside the decoder.

Use the original log1p observations. Subtracting a fixed reference leaves
the within-perturbation variance unchanged. Treat the global control mean
as fixed. This estimate assumes independent cells within each perturbation.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .score_joint import digest
from .trial.off_basis import residual_bank


@torch.no_grad()
def main() -> None:
    root = Path("work/sensitivity/R1_100")
    raw = torch.load(
        root / "response_data.pt", map_location="cpu", weights_only=True, mmap=True
    )["data"]
    state = torch.load(root / "dependency.pt", map_location="cpu", weights_only=True)
    cells = torch.load(
        root / "cell_pool.pt", map_location="cpu", weights_only=True, mmap=True
    )
    labels = np.load("work/axes.npz")["labels"]
    y = np.load("graph/y.npy", mmap_mode="r")
    groups: dict[str, list[int]] = {k: [] for k in raw["perturbations"]["fit"]}
    for i, k in enumerate(labels):
        if k in groups:
            groups[k].append(i)
    n = np.array([len(g) for g in groups.values()])
    assert len(groups) == 1703 and n.min() > 1 and y.shape == (len(labels), 5000)
    np.testing.assert_array_equal(n, np.diff(cells["offsets"].numpy()))
    basis = state["basis"].cuda().double()
    truth = raw["fit_truth"].cuda().double()
    signal = residual_bank(truth, basis).square().sum(1)
    q = torch.linalg.qr(basis, mode="reduced").Q
    trace = []
    means = []
    # Accumulate moments in double precision. Chunk by perturbation so that
    # the complete cell matrix never needs to reside in GPU memory.
    indexes = list(groups.values())
    for start in range(0, len(n), 32):
        block = indexes[start : start + 32]
        x = torch.tensor(y[np.concatenate(block)], device="cuda", dtype=torch.float64)
        sizes = [len(g) for g in block]
        mu = torch.stack([v.mean(0) for v in x.split(sizes)])
        means.append(mu)
        centered = torch.cat([v - m for v, m in zip(x.split(sizes), mu, strict=True)])
        projected = centered - (centered @ q) @ q.T
        trace.append(
            torch.stack([v.sum() for v in projected.square().sum(1).split(sizes)])
        )
    # All 1,703 rows should recover the same global control vector.
    reference = torch.cat(means) - truth
    err = float((reference - reference.mean(0)).abs().amax())
    assert err < 1e-5, err
    noise = torch.cat(trace) / torch.tensor(n * (n - 1), device="cuda")
    assert (signal > 0).all() and (noise >= 0).all()
    weight = (1 - noise / signal).clamp(0.05, 1).float().cpu()
    prior = state["reliability_raw"].clamp_min(0.05).cpu().reshape(-1)
    assert weight.shape == prior.shape == (1703,)
    np.savez(
        "graph/noise.npz",
        weight=weight.numpy(),
        n=n,
        noise=noise.cpu().numpy(),
        signal=signal.cpu().numpy(),
        perts=list(groups),
    )
    report = dict(
        cells=int(n.sum()),
        max_error=err,
        mean=float(weight.mean()),
        original=float(prior.mean()),
        floor=int((weight == 0.05).sum()),
        correlation=float(torch.corrcoef(torch.stack([prior, weight]))[0, 1]),
        code=digest(Path(__file__)),
        basis_source=digest(root / "dependency.pt"),
        cell_panel=digest(Path("graph/y.npy")),
    )
    print(report)
    Path("graph/noise.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
