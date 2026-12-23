"""Install a bounded, cached cell gather for the capped RICO teacher."""

import hashlib
import importlib
import json
import os
import runpy
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch


class Pool(Protocol):
    offsets: np.ndarray
    seen: np.ndarray
    _capped_table: np.ndarray
    _capped_counts: np.ndarray


def gather_cells(
    pool: Pool, idx: Sequence[int] | np.ndarray, mode: str, track: bool
) -> np.ndarray:
    if mode not in ("all", "farthest192"):
        raise ValueError(mode)
    if not hasattr(pool, "_capped_table"):
        offsets = pool.offsets
        counts = np.diff(offsets)
        if counts.min() < 1 or counts.max() > 32:
            raise ValueError("This specialization requires a 1–32 cell pool")
        columns = np.arange(counts.max(), dtype=np.int64)
        pool._capped_table = np.where(
            columns < counts[:, None], offsets[:-1, None] + columns, -1
        )
        pool._capped_counts = counts
    ids = np.asarray(idx, dtype=np.int64)
    width = pool._capped_counts[ids].max()
    gather = pool._capped_table[ids, :width]
    if track:
        np.add.at(pool.seen, gather[gather >= 0], 1)
    return gather


def validate() -> None:
    """Time the exact original and candidate gather paths on the assigned pool."""
    ref = Path(os.environ["REF_LIB"])
    sys.path.insert(0, str(ref))
    teacher = importlib.import_module("rico.domain.mil.teacher")
    payload = torch.load(
        Path(os.environ["SOURCE"]) / "work/sensitivity/independent/cell_pool.pt",
        weights_only=True,
        map_location="cpu",
    )
    pool = teacher.ResidentCellPool(**payload)
    rng = np.random.default_rng(1223)
    batches = list(np.array_split(rng.permutation(len(pool.offsets) - 1), 14))
    batches += [np.array([0, 0, 1]), np.array([1])]

    def reference(idx: np.ndarray, mode: str, track: bool) -> np.ndarray:
        rows = [pool.indices(int(i), mode, 0) for i in idx]
        gather = np.full((len(rows), max(map(len, rows))), -1, np.int64)
        for i, row in enumerate(rows):
            assert len(row) == len(np.unique(row))
            gather[i, : len(row)] = row
            if track:
                pool.seen[row] += 1
        return gather

    def measure(
        fn: Callable[[np.ndarray, str, bool], np.ndarray],
    ) -> tuple[float, str, np.ndarray]:
        pool.seen.fill(0)
        checksum = hashlib.sha256()
        start = time.perf_counter()
        for _ in range(5):
            for mode in ("all", "farthest192"):
                for idx in batches:
                    checksum.update(fn(idx, mode, True).tobytes())
        return time.perf_counter() - start, checksum.hexdigest(), pool.seen.copy()

    before, digest, seen = measure(reference)
    after, new_digest, new_seen = measure(lambda i, m, t: gather_cells(pool, i, m, t))
    np.testing.assert_array_equal(seen, new_seen)
    if digest != new_digest:
        raise ValueError("Cell membership changed")
    print(
        json.dumps(
            dict(
                reference_s=before,
                vector_s=after,
                gather_sha=digest,
                gather_speedup=before / after,
            )
        ),
        flush=True,
    )


def marginals(pool: Pool, values: torch.Tensor) -> torch.Tensor:
    """Keep each projected channel's mean and variance with independent Gaussian residuals."""
    rows = pool._capped_table
    mask = (rows >= 0)[:, :, None]
    count = mask.sum(axis=1, keepdims=True)
    x = values.detach().cpu().numpy()[rows.clip(0)].astype(np.float64)
    mean = (x * mask).sum(axis=1, keepdims=True) / count
    energy = np.square((x - mean) * mask).sum(axis=1, keepdims=True)
    z = np.random.default_rng(int(os.environ["DRAW"])).standard_normal(x.shape)
    z = (z - (z * mask).sum(axis=1, keepdims=True) / count) * mask
    norm = np.square(z).sum(axis=1, keepdims=True)
    y = mean + z * np.sqrt(energy / np.where(norm > 0, norm, 1.0))
    np.testing.assert_allclose(
        (y * mask).sum(axis=1, keepdims=True) / count, mean, atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.square((y - mean) * mask).sum(axis=1, keepdims=True),
        energy,
        atol=1e-6,
        rtol=1e-6,
    )
    return torch.as_tensor(y[rows >= 0], dtype=values.dtype, device=values.device)


def install() -> None:
    integrate = importlib.import_module("placement.integrate")

    original = integrate.install

    def instrument(mil: Path, hashes: dict[str, str]) -> None:
        original(mil, hashes)
        path = mil / "teacher.py"
        if (
            integrate.digest(path)
            != "96aa28dbf7206c589a535ee31402a2638cba8aaedd526b223d8c187b738e373b"
        ):
            raise ValueError("Teacher revision changed")
        text = path.read_text()
        first = text.index(
            "        rows = [self.indices(int(i), mode, epoch) for i in idx]"
        )
        end = text.index("        from placement import hooks as v2", first)
        path.write_text(
            text[:first] + "        from redraw_variant import gather_cells\n"
            "        gather = gather_cells(self, idx, mode, track)\n" + text[end:]
        )
        if os.environ["BAG"].endswith("_gauss"):
            integrate.edit(
                path,
                "        value = self.values[self.tensor(gather.clip(0))]",
                """        if not hasattr(self, "_marginals"):
            from redraw_variant import marginals
            self._marginals = marginals(self, self.values)
        value = self._marginals[self.tensor(gather.clip(0))]""",
            )
        hashes["teacher"] = integrate.digest(path)
        hashes["redraw_variant"] = integrate.digest(Path(__file__))

    setattr(integrate, "install", instrument)
    runpy.run_module("variant", run_name="__main__")


if __name__ == "__main__":
    if os.getenv("CHECK_GATHER"):
        validate()
    else:
        install()
