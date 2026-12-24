"""Keep the G graph student and replace only its teacher's cell encoder."""

import importlib
import os
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn


class Pool(Protocol):
    offsets: np.ndarray
    values: Tensor
    seen: np.ndarray
    farthest: dict[int, np.ndarray]
    _tables: dict[str, tuple[np.ndarray, np.ndarray, Tensor]]


def prepare(pool: Pool, mode: str) -> tuple[np.ndarray, np.ndarray, Tensor]:
    """Materialize membership and standardized statistics once per FIT sampling policy."""
    if mode not in ("all", "farthest192"):
        raise ValueError(mode)
    n = np.diff(pool.offsets)
    if len(n) != 1703 or n.min() < 1:
        raise ValueError("Invalid training bag counts")
    counts = np.minimum(n, 192) if mode == "farthest192" else n
    cols = np.arange(counts.max())
    table = np.where(cols < counts[:, None], pool.offsets[:-1, None] + cols, -1)
    for i in np.flatnonzero(counts != n):
        cells = pool.farthest[int(i)]
        if (
            len(np.unique(cells)) != 192
            or cells.min() < pool.offsets[i]
            or cells.max() >= pool.offsets[i + 1]
        ):
            raise ValueError("Invalid farthest-cell membership")
        table[i] = cells
    values = pool.values.detach().cpu().numpy()[table[table >= 0]].astype(np.float64)
    offsets = np.r_[0, counts.cumsum()[:-1]]
    mean = np.add.reduceat(values, offsets, axis=0) / counts[:, None]
    values -= np.repeat(mean, counts, axis=0)
    np.square(values, out=values)
    variance = np.add.reduceat(values, offsets, axis=0) / np.maximum(
        counts[:, None] - 1, 1
    )
    stats = np.column_stack((mean, variance, np.log(counts)))
    stats = (stats - stats.mean(0)) / np.maximum(stats.std(0), 1e-6)
    if stats.shape != (1703, 129) or not np.isfinite(stats).all():
        raise ValueError("Invalid summary features")
    return (
        table,
        counts,
        torch.as_tensor(stats, dtype=torch.float32, device=pool.values.device),
    )


def view(pool: Pool, idx: np.ndarray, mode: str, track: bool) -> tuple[Tensor, Tensor]:
    if not hasattr(pool, "_tables"):
        pool._tables = {}
    if mode not in pool._tables:
        pool._tables[mode] = prepare(pool, mode)
    table, counts, features = pool._tables[mode]
    ids = np.asarray(idx, dtype=np.int64)
    gather = table[ids, : counts[ids].max()]
    if track:
        np.add.at(pool.seen, gather[gather >= 0], 1)
    importlib.import_module("placement.hooks").draws.update(gather.tobytes())
    result = features[torch.as_tensor(ids, device=features.device)]
    return result, torch.ones((len(ids), 1), dtype=torch.bool, device=result.device)


def replace_pooling(encoder: nn.Module, width: int, seed: int) -> None:
    """Retain the existing query, gamma, and coefficient heads and preserve RNG state."""
    for name in (
        "response_encoder",
        "attn_v",
        "attn_w",
        "cell_self_attn",
        "cell_attn_norm",
    ):
        delattr(encoder, name)
    hidden = {64: 682, 129: 511}[width]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed + 7901)
        encoder.response_encoder = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 128),
        ).cuda()


def install() -> None:
    integrate = importlib.import_module("placement.integrate")
    original = integrate.install
    arm = os.environ["TEACHER_ARM"]

    def instrument(mil: Path, hashes: dict[str, Any]) -> None:
        original(mil, hashes)
        path = mil / "teacher.py"
        if (
            integrate.digest(path)
            != "96aa28dbf7206c589a535ee31402a2638cba8aaedd526b223d8c187b738e373b"
        ):
            raise ValueError("Unexpected teacher code")
        if arm != "attention":
            width = {"mean": 64, "moments": 129}[arm]
            text = path.read_text()
            start = text.index(
                "    def forward(", text.index("class CellResponseTeacher")
            )
            end = text.index("class ResidentCellPool", start)
            text = (
                text[:start]
                + f"""
        from full_teacher import replace_pooling
        replace_pooling(self.encoder, {width}, seed)

    def forward(self, identity, bag, mask):
        e = self.encoder
        h = e.response_encoder(bag[:, :{width}])
        pooled = (1.0 + self.gamma(identity)) * h + e.identity_query(identity)
        return F.normalize(pooled, dim=1), e.coeff_head(pooled)


"""
                + text[end:]
            )
            start = text.index(
                "        rows = [self.indices(int(i), mode, epoch) for i in idx]"
            )
            end = text.index("    def chunks(", start)
            text = (
                text[:start]
                + """        from full_teacher import view
        return view(self, idx, mode, track)

"""
                + text[end:]
            )
            compile(text, str(path), "exec")
            path.write_text(text)
        hashes["teacher"] = integrate.digest(path)
        hashes["full_teacher"] = integrate.digest(Path(__file__))

    setattr(integrate, "install", instrument)
    integrate.main()


if __name__ == "__main__":
    start_time = time.monotonic()
    install()
    print("FIT_SECONDS", time.monotonic() - start_time, flush=True)
