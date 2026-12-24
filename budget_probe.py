"""Nested equal-budget K562 probe with RICO's attention teacher and ridge student."""

import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DEVICE = os.environ.get("BUDGET_DEVICE", "cuda")
ROOT = Path("budget_output")
WORK = Path("corrected/work")
GRID = ((425, 64), (850, 32), (1700, 16))
INPUTS = {
    "axis.npz": "d8e359e7b43660f9938e376b5bb57af15988e420dae7745a6055424e355680b4",
    "observed.npy": "4fb2ef871196224576a7a5be7b4644bc4727f829f4d36582dab17e7e12e5026c",
    "corrected/work/priors.npz": "112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94",
    "string/work/sensitivity/lib/rico/domain/mil/teacher.py": "c09566086da4074926ee016829f395321849dd566cbfabd9c54a5278fe1d2f60",
}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order_cells(pert: np.ndarray, gem: np.ndarray, seed: int) -> list[np.ndarray]:
    """Interleave lane-specific random orders and retain nested prefixes."""
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(pert >= 0)
    ordered = rows[np.lexsort((rng.random(len(rows)), gem[rows], pert[rows]))]
    groups = np.r_[
        0,
        np.flatnonzero((np.diff(pert[ordered]) != 0) | (np.diff(gem[ordered]) != 0))
        + 1,
    ]
    size = np.diff(np.r_[groups, len(rows)])
    rank = np.arange(len(rows)) - np.repeat(groups, size)
    priority = (rank + rng.random(len(rows))) / np.repeat(size, size)
    cells = ordered[np.lexsort((priority, pert[ordered]))]
    return np.split(cells, np.bincount(pert[rows]).cumsum()[:-1])


def allocate(available: np.ndarray, cap: int, redistribute: bool) -> np.ndarray:
    counts = np.minimum(available, cap)
    if redistribute:
        while counts.sum() < 27200:
            spare = np.flatnonzero(available > counts)
            if len(spare) == 0:
                raise ValueError("Infeasible common budget")
            counts[spare[: 27200 - counts.sum()]] += 1
    return counts


def normalized(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-6)


def frame(x: torch.Tensor, width: int) -> torch.Tensor:
    """Fit a right singular frame on selected donors only."""
    _, v = torch.linalg.eigh(x.double() @ x.double().T)
    raw = x.double().T @ v[:, -width:].flip(1)
    q = torch.linalg.qr(raw, mode="reduced").Q
    pivot = q[q.abs().argmax(0), torch.arange(width, device=DEVICE)]
    return (q * pivot.sign()).float()


def train_keys(
    bag: torch.Tensor,
    mask: torch.Tensor,
    identity: torch.Tensor,
    targets: torch.Tensor,
    seed: int,
    output: Path,
) -> torch.Tensor:
    teacher = importlib.import_module("rico.domain.mil.teacher")
    torch.manual_seed(seed)
    model = teacher.PrivilegedTeacher(64, 128).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    batches = torch.randint(
        len(bag), (224, 64), generator=torch.Generator().manual_seed(seed)
    ).to(DEVICE)
    for ids in batches:
        opt.zero_grad(set_to_none=True)
        _, pred = model(identity[ids], bag[ids], mask[ids])
        loss = F.mse_loss(pred, targets[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        keys = torch.cat(
            [
                model(identity[i], bag[i], mask[i])[0]
                for i in torch.arange(len(bag), device=DEVICE).split(128)
            ]
        )
    torch.save(
        dict(model=model.state_dict(), batches=batches.cpu(), keys=keys.cpu()), output
    )
    return keys


def predict(
    cells: np.ndarray, counts: np.ndarray, prior: np.ndarray, seed: int, dest: Path
) -> dict[str, np.ndarray]:
    n = len(counts)
    x = torch.as_tensor(cells, device=DEVICE)
    offsets = np.r_[0, counts.cumsum()[:-1]]
    idx = offsets[:, None] + np.arange(counts.max())
    mask = torch.as_tensor(idx < (offsets + counts)[:, None], device=DEVICE)
    gather = torch.as_tensor(idx, device=DEVICE).masked_fill(~mask, 0)
    y = (x[gather] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    z = torch.as_tensor(prior, device=DEVICE, dtype=torch.float32)
    sd = z[:n].std(0, unbiased=False)
    z = ((z - z[:n].mean(0)) / sd.clamp_min(1e-6))[:, sd > 0]
    k = z @ z[:n].T
    k = k / k[:n].diag().mean()
    ridge = torch.linalg.solve(k[:n] + torch.eye(n, device=DEVICE), k[n:].T).T
    cosine = F.normalize(z[n:]) @ F.normalize(z[:n]).T
    nearest = torch.argsort(cosine, descending=True, stable=True)[:, :32]
    basis = frame(y, 210)
    bag = normalized(x @ basis[:, :64])[gather] * mask[..., None]
    features = normalized(z[:n] @ frame(z[:n], 64))
    keys = train_keys(bag, mask, features, normalized(y @ basis), seed, dest)
    queries = F.normalize(ridge @ (keys - keys.mean(0)) + keys.mean(0))
    predictions = dict(
        ridge=ridge @ y + y.mean(0),
        knn=y[nearest].mean(1),
        mil=F.softmax((queries @ keys.T) / 0.1, dim=1) @ y,
    )
    return {name: value.cpu().numpy() for name, value in predictions.items()}


def run_draw(
    axis: dict[str, np.ndarray],
    y: np.ndarray,
    control: np.ndarray,
    prior: np.ndarray,
    seed: int,
) -> None:
    groups = order_cells(axis["pert"], axis["gem"], seed)
    order = np.random.default_rng(seed + 10000).permutation(1703)
    for n, cap in GRID:
        chosen = order[:n]
        available = np.array([len(groups[i]) for i in chosen])
        for policy in ("balanced", "capped"):
            key = f"{seed}_{n}_{policy}"
            path = ROOT / f"{key}.npz"
            if path.exists():
                continue
            counts = allocate(available, cap, policy == "balanced")
            sort = np.argsort(chosen)
            selected = chosen[sort]
            counts = counts[sort]
            rows = np.concatenate(
                [groups[i][:c] for i, c in zip(selected, counts, strict=True)]
            )
            np.testing.assert_array_equal(
                axis["pert"][rows], np.repeat(selected, counts)
            )
            if len(np.unique(rows)) != len(rows):
                raise ValueError("Repeated cell")
            start = time.monotonic()
            pred = predict(
                y[rows] - control,
                counts,
                prior[np.r_[selected, 1703:2057]],
                seed,
                ROOT / f"{key}.pt",
            )
            if not all(np.isfinite(v).all() for v in pred.values()):
                raise ValueError(key)
            temp = ROOT / "pending.npz"
            np.savez(
                temp,
                counts=counts,
                rows=rows,
                selected=selected,
                mil=pred["mil"],
                ridge=pred["ridge"],
                knn=pred["knn"],
            )
            temp.rename(path)
            print(
                key,
                counts.sum(),
                counts.min(),
                counts.max(),
                sha(path),
                time.monotonic() - start,
                flush=True,
            )


def main() -> None:
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(Path("string/work/sensitivity/lib").resolve()))
    ROOT.mkdir(exist_ok=True)
    for name, digest in INPUTS.items():
        if sha(Path(name)) != digest:
            raise ValueError(name)
    with np.load("axis.npz", allow_pickle=False) as source:
        axis = {key: source[key] for key in ("pert", "gem", "gene", "names")}
    y = np.load("observed.npy", mmap_mode="r")
    packet = WORK / "sensitivity/independent/response_data.pt"
    data = torch.load(packet, weights_only=True, mmap=True, map_location="cpu")["data"]
    np.testing.assert_array_equal(axis["gene"], data["gene_ids"])
    np.testing.assert_array_equal(axis["names"], data["perturbations"]["fit"])
    names = np.concatenate([data["perturbations"][s] for s in ("fit", "tune", "hold")])
    rows = np.concatenate(
        [data["split_rows"][s].numpy() for s in ("fit", "tune", "hold")]
    )
    np.testing.assert_array_equal(rows, np.arange(2057))
    if len(set(names)) != 2057 or y.shape != (len(axis["pert"]), 5000):
        raise ValueError("Axis mismatch")
    np.savez(ROOT / "axes.npz", names=names, genes=axis["gene"])
    control = y[axis["pert"] < 0].mean(0, dtype=np.float64).astype(np.float32)
    prior = np.load(WORK / "priors.npz")["modern_annotations"]
    for seed in (1223, 1224, 1225):
        run_draw(axis, y, control, prior, seed)
    receipt = dict(
        inputs=INPUTS,
        axes_source=sha(packet),
        code=sha(Path(__file__)),
        torch=str(torch.__version__),
        device=DEVICE,
        numpy=np.__version__,
        files={p.name: sha(p) for p in ROOT.glob("*") if p.suffix in (".pt", ".npz")},
    )
    (ROOT / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
