"""Grade paired same-GEM and unrestricted-OT prediction archives on CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

REFERENCES = {
    "tune": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "hold": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
}
OT = {
    123464: "83a79b3e8d3c366b2dc6c02aca0f655c32afd114eb9a3173f49b3521b347ab2d",
    123465: "9e166640f99dbbdbb3eaec5eb49838761eb26996a928372f1e8c6ade7d41a772",
    123466: "f97e56b4a716e437b053154adc59e9952e9682322adb6689611177c4e0ad0855",
}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def align(archive: np.lib.npyio.NpzFile, split: str, ids: list[str], device: torch.device) -> Tensor:
    """Read labels from the archive and transfer the aligned prediction once."""
    names = archive[split + "_names"].astype(str).tolist()
    index = {name: row for row, name in enumerate(names)}
    if len(index) != len(names) or len(ids) != len(names) or set(ids) != index.keys():
        raise ValueError(f"Unexpected prediction axis for {split}")
    values = archive[split][[index[name] for name in ids]]
    return torch.as_tensor(values, device=device, dtype=torch.float64)


def check_gem(directory: Path, seed: int) -> str:
    """Require the completed FIT-only epoch-16 model before any label access."""
    manifest = {
        name: sha for sha, name in map(str.split, (directory / "receipt.sha").read_text().splitlines())
    }
    for name in ("training.json", "predictions.npz", "spec.json"):
        if digest(directory / name) != manifest[name]:
            raise ValueError(f"Same-GEM receipt differs: {name}")
    fit = json.loads((directory / "training.json").read_bytes())
    if (
        fit["seed"] != seed or fit["selected_epoch"] != 16 or fit["completed_passes"] != 16
        or fit["HOLD_outcome_access"] is not False
    ):
        raise ValueError("Expected a completed FIT-only epoch-16 checkpoint")
    return manifest["predictions.npz"]


def score(seed: int, gem: Path, inputs: Path) -> dict[str, object]:
    """Score both fixed predictors on the same target, exporting split means only."""
    gem_hash = check_gem(gem, seed)
    ot_path = inputs / f"ot-{seed}.npz"
    if digest(ot_path) != OT[seed]:
        raise ValueError("Unrestricted OT predictions differ from the archived run")
    device = torch.device("cuda:0")
    summary = {}
    with (
        np.load(gem / "predictions.npz", allow_pickle=False) as b,
        np.load(ot_path, allow_pickle=False) as o,
    ):
        for split, reference in REFERENCES.items():
            path = inputs / f"{split}.npz"
            if digest(path) != reference:
                raise ValueError(f"{split} evaluation reference differs")
            with np.load(path, allow_pickle=False) as target:
                truth = torch.as_tensor(target["historical"], device=device, dtype=torch.float64)
                ids = target["perts"].astype(str).tolist()
            predictions = torch.stack((align(b, split, ids, device), align(o, split, ids, device)))
            if predictions.shape[1:] != truth.shape or truth.shape[1] != 5000:
                raise ValueError("Prediction and evaluation gene axes differ")
            p = predictions - predictions.mean(-1, keepdim=True)
            t = truth - truth.mean(-1, keepdim=True)
            scores = (F.normalize(p, dim=-1) * F.normalize(t, dim=-1)).sum(-1)
            torch.ops.aten._assert_async.msg(scores.isfinite().all(), "Nonfinite GEM score")
            means = scores.mean(1)
            delta = (scores[0] - scores[1]).mean()
            summary[split] = dict(same_gem=means[0].item(), unrestricted_ot=means[1].item(), difference=delta.item())
    return dict(metric_id="pearson_delta", seed=seed, epoch=16, results=summary, gem_prediction_sha256=gem_hash, ot_prediction_sha256=OT[seed])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    if "RTX PRO 6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The same-GEM scoring runtime requires the assigned RTX")
    root = Path.home() / "p8/g/run_B_0_1223_original_G"
    print(json.dumps([score(seed, root / f"b_{seed}", args.inputs) for seed in args.seeds], allow_nan=False))


if __name__ == "__main__":
    main()
