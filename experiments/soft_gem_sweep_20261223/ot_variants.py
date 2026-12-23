"""Compute GEM-residualized (R) and soft-GEM (S) OT control references on GPU."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

OBSERVED_SHA = "4fb2ef871196224576a7a5be7b4644bc4727f829f4d36582dab17e7e12e5026c"
COORDS_SHA = "6e41786552f595a93f9744d15f2777a580e169923f35470565c1f505cf707271"
AXIS_SHA = "d8e359e7b43660f9938e376b5bb57af15988e420dae7745a6055424e355680b4"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _whiten_on_controls(
    coefficients: np.ndarray,
    control_mask: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    """Center and whiten control-state coordinates using only control cells."""
    controls = coefficients[control_mask]
    if controls.shape[0] == 0:
        raise ValueError("transport requires canonical control cells")
    mean = controls.mean(axis=0, keepdims=True)
    centered = np.asarray(coefficients - mean, dtype=np.float32)
    control_centered = centered[control_mask]
    covariance = (control_centered.T @ control_centered) / float(
        control_centered.shape[0]
    )
    covariance += np.eye(covariance.shape[0], dtype=np.float32) * ridge
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1.0e-8)
    whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return np.asarray(centered @ whitening, dtype=np.float32, order="C")


def _match(
    c: np.ndarray,
    t: np.ndarray,
    m: np.ndarray,
    *,
    t_gem: torch.Tensor | None = None,
    c_gem: torch.Tensor | None = None,
    gem_penalty: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run unbalanced Sinkhorn without Triton-triggering 3D bmm."""
    device = torch.device("cuda")
    c_t = torch.tensor(c, device=device)
    x_t = torch.tensor(t, device=device)
    mi = torch.tensor(m, device=device)
    cost = (
        x_t.square().sum(-1, keepdim=True) + c_t.square().sum(1) - 2.0 * (x_t @ c_t.T)
    ).clamp_min(0.0) / float(c_t.shape[1])
    if gem_penalty > 0.0 and t_gem is not None and c_gem is not None:
        mismatch = (t_gem[:, :, None] != c_gem[None, None, :]).float()
        cost = cost + gem_penalty * mismatch
    k = torch.exp(-cost / 0.5).clamp_min(1e-30) * mi[:, :, None]
    a = mi / mi.sum(1, keepdim=True)
    b = torch.full((len(m), len(c)), 1.0 / len(c), device=device)
    u, v = a, b
    err = torch.zeros((), device=device)
    for i in range(60):
        up = (a / (k * v[:, None, :]).sum(2).clamp_min(1e-30)) ** (2.0 / 3.0)
        vp = (b / (k * up[:, :, None]).sum(1).clamp_min(1e-30)) ** (2.0 / 3.0)
        if i == 59:
            err = torch.maximum((u - up).abs().max(), (v - vp).abs().max())
        u, v = up, vp
    plan = k * u[:, :, None] * v[:, None, :]
    prob = plan / plan.sum(2, keepdim=True).clamp_min(1e-30)
    return prob[mi], err


def _compute_lane_shift(
    ctrl_raw: torch.Tensor,
    ctrl_gem: torch.Tensor,
    n_genes: int,
) -> torch.Tensor:
    """Compute per-GEM control shift relative to the global control mean."""
    global_mean = ctrl_raw.double().mean(0).float()
    lane_means = torch.zeros(
        (49, n_genes), device=ctrl_raw.device, dtype=torch.float32
    )
    for lane in range(1, 49):
        lane_mask = ctrl_gem == lane
        if not lane_mask.any():
            raise ValueError(f"GEM {lane} has no controls")
        lane_means[lane] = ctrl_raw[lane_mask].double().mean(0).float()
    return lane_means - global_mean[None, :]


def _build_bags(pert: np.ndarray, treated: np.ndarray) -> list[np.ndarray]:
    """Group treated indices by perturbation, sorted by bag size."""
    seq = np.argsort(pert[treated], kind="stable")
    return sorted(
        np.split(seq, np.where(np.diff(pert[treated][seq]))[0] + 1), key=len
    )


def _load_validated_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verify input digests and load axis, coords, and observed arrays."""
    if _sha256(Path("observed.npy")) != OBSERVED_SHA:
        raise ValueError("observed.npy digest mismatch")
    if _sha256(Path("axis.npz")) != AXIS_SHA:
        raise ValueError("axis.npz digest mismatch")
    axis = np.load("axis.npz")
    coords = np.load("coords.npy")
    observed = np.load("observed.npy", mmap_mode="r")
    gem, pert = axis["gem"], axis["pert"]
    if coords.shape != (len(gem), 22) or not np.isfinite(coords).all():
        raise ValueError("Unexpected coords.npy shape or non-finite values")
    return gem, pert, coords, observed


def _pad_batch(part: list[np.ndarray]) -> np.ndarray:
    """Pad a list of perturbation cell-index arrays into a rectangular matrix."""
    arr = np.full((len(part), len(part[-1])), -1, dtype=np.int64)
    for idx, bag in enumerate(part):
        arr[idx, : len(bag)] = bag
    return arr


def transport(mode: str, gem_penalty: float = 0.25) -> None:
    """Build R.npy (GEM-residualized OT) or S.npy (soft-GEM OT)."""
    if mode not in {"R", "S"}:
        raise ValueError(f"Unsupported mode: {mode}")
    gem, pert, coords, observed = _load_validated_inputs()
    keep = np.flatnonzero(pert < 0)
    treated = np.flatnonzero(pert >= 0)
    whitened = _whiten_on_controls(
        np.concatenate((coords[keep], coords[treated])),
        np.arange(len(keep) + len(treated)) < len(keep),
        ridge=1e-4,
    )
    c_coords, t_coords = whitened[: len(keep)], whitened[len(keep) :]

    device = torch.device("cuda")
    ctrl_raw = torch.tensor(observed[keep], device=device)
    ctrl_gem = torch.tensor(gem[keep].astype(np.int64), device=device)
    lane_shift = _compute_lane_shift(ctrl_raw, ctrl_gem, observed.shape[1])
    ctrl_target = ctrl_raw - lane_shift[ctrl_gem] if mode == "R" else ctrl_raw

    out = np.lib.format.open_memmap(
        mode + ".tmp", mode="w+", dtype="f4", shape=observed.shape
    )
    ok = np.zeros(len(pert), dtype=bool)
    errors: list[torch.Tensor] = []
    bags = _build_bags(pert, treated)
    j = 0
    while j < len(bags):
        end = min(len(bags), j + 128)
        while end - j > 1 and (end - j) * len(bags[end - 1]) * len(c_coords) > 5_500_000:
            end -= 1
        part = bags[j:end]
        j = end
        arr = _pad_batch(part)
        t_gem_t = (
            torch.tensor(np.where(arr >= 0, gem[treated[arr]], 0), device=device, dtype=torch.int64)
            if mode == "S"
            else None
        )
        prob, err = _match(
            c_coords,
            t_coords[arr],
            arr >= 0,
            t_gem=t_gem_t,
            c_gem=ctrl_gem if mode == "S" else None,
            gem_penalty=gem_penalty if mode == "S" else 0.0,
        )
        errors.append(err)
        ix = treated[np.concatenate(part)]
        if ok[ix].any():
            raise ValueError("Duplicate treated cell assignment")
        ok[ix] = True
        ref = prob @ ctrl_target
        if mode == "R":
            ref = ref + lane_shift[torch.tensor(gem[ix].astype(np.int64), device=device)]
        if not torch.isfinite(ref).all() or (prob.sum(1) - 1.0).abs().max() >= 1e-5:
            raise ValueError("Transport validation failed")
        out[ix] = ref.cpu().numpy()

    max_err = float(torch.stack(errors).max())
    print(f"mode={mode} max scaling update={max_err}")
    if not np.array_equal(ok, pert >= 0) or max_err >= 1e-5:
        raise ValueError(f"Transport incomplete or unconverged: {max_err}")
    out.flush()
    Path(mode + ".tmp").rename(mode + ".npy")


if __name__ == "__main__":
    transport(sys.argv[1], float(sys.argv[2]))
