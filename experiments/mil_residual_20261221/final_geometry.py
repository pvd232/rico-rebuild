"""Post hoc geometry probes for the frozen models. No fitting or routing.

Run on the scorer with python -m arm.final_geometry. Comparisons use the
input coordinates alone. The trained retrieval distribution can differ.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .step_init import FIT, annotations, check_prior, normalize
from .train import digest

ROOT = Path("final")
SPLITS = {"tune": slice(FIT, 1785), "hold": slice(1785, None)}


@torch.no_grad()
def main() -> None:
    prior = Path("work/priors.npz")
    check_prior(prior)
    features = annotations(prior)
    audit = json.loads((ROOT / "paired/scores.json").read_text())
    geometry = {}
    results = {}
    for arm in ("frozen", "control"):
        key = arm + "_123464"
        path = ROOT / key / "model.pt"
        assert digest(path) == audit["records"][key]["model"]
        state = torch.load(path, map_location="cuda", weights_only=True)["dependency"]
        target = state["family_target"].double()
        # The positive learning rate cancels when standardizing each output.
        cross = features[:FIT].T @ (target - target.mean(0))
        one = F.normalize(normalize(features @ cross), dim=1)
        coords = state["family"].double()
        two = F.normalize(coords, dim=1)
        geometry[arm] = {}
        results[arm] = {}
        for split, rows in SPLITS.items():
            a = (one[rows] @ one[:FIT].T).topk(16).indices
            scores, b = (two[rows] @ two[:FIT].T).topk(16)
            geometry[arm][split] = (
                scores.cpu(),
                b.cpu(),
                coords[rows].norm(dim=1).cpu(),
            )
            results[arm][split] = dict(
                count=len(a),
                same_first=int((a[:, 0] == b[:, 0]).sum()),
                overlap=float((a[:, :, None] == b[:, None, :]).any(2).double().mean()),
                cosine=float((one[rows] * two[rows]).sum(1).mean()),
            )
    for split in SPLITS:
        path = ROOT / "paired" / f"{split}.npz"
        assert digest(path) == audit["scores"][split]
        with np.load(path) as data:
            delta = np.stack(
                [
                    data[f"control_{s}"] - data[f"frozen_{s}"]
                    for s in range(123464, 123467)
                ]
            )
            old = np.mean(
                [data[f"joint_noise_{s}"] for s in range(123464, 123467)], axis=0
            )
        with np.load(f"graph/{split}.npz") as archive, np.load(path) as data:
            np.testing.assert_array_equal(archive["perts"], data["perts"])
            previous = (
                np.mean(
                    [archive[f"control_noise_{s}"] for s in range(123464, 123467)],
                    axis=0,
                )
                - old
            )
        d = delta.mean(0)
        r, i, n = geometry["control"][split]
        s, j, m = geometry["frozen"][split]
        fields = {
            "peak": r[:, 0] - s[:, 0],
            "margin": (r[:, 0] - r[:, 1]) - (s[:, 0] - s[:, 1]),
            "top16": r.mean(1) - s.mean(1),
            "log_norm": torch.log(n / m),
            "spread": r.std(1) - s.std(1),
            "shared": (i[:, :, None] == j[:, None, :]).any(2).sum(1),
            "response_peak": s[:, 0],
            "control_peak": r[:, 0],
        }
        measures = {}
        for label, tensor in fields.items():
            v = tensor.numpy()
            measures[label] = dict(
                correlation=float(np.corrcoef(v, d)[0, 1]),
                positive_count=int((v > 0).sum()),
                positive_mean=float(d[v > 0].mean()),
                quartiles=[
                    float(d[k].mean()) for k in np.array_split(np.argsort(v), 4)
                ],
            )
        results[split] = dict(
            control_wins_all=int((delta.min(0) > 0).sum()),
            response_wins_all=int((delta.max(0) < 0).sum()),
            previous_gap_correlation=float(np.corrcoef(previous, d)[0, 1]),
            probes=measures,
        )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
