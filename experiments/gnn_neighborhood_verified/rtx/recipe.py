"""The study's resolved G recipe. Keep the 32-pass rate horizon for every prefix."""

import json
import math
from collections.abc import Mapping
from pathlib import Path

LEVELS = {
    "init_steps": (1, 2, 4, 8, 16),
    "projection_lr": (0.0001, 0.0003, 0.001, 0.003),
    "noise": (0.2, 0.4, 0.6, 0.8, 1.0),
    "proxy_weight": (0.01, 0.03, 0.1, 0.3, 1.0),
    "graph_lr": (0.0003, 0.001, 0.003),
    "neighbors": (4, 8, 16, 32, 64),
    "proxy_temp": (0.06, 0.12, 0.18, 0.24, 0.36),
    "hidden_fraction": (0.1, 0.2, 0.3, 0.4),
    "initial_temp": (0.075, 0.095, 0.115, 0.135, 0.155),
    "metric_lr": (0.0001, 0.0003, 0.001),
    "orthogonality": (0.01, 0.03, 0.1, 0.3),
    "annotation_ratio": (0.25, 0.5, 1.0, 2.0, 4.0),
    "base_lr": (0.0003, 0.0006, 0.001, 0.002),
    "backbone_decay": (0.00001, 0.0001, 0.001),
    "reconstruction_weight": (0.01, 0.03, 0.1, 0.3),
}
DEFAULT = dict(
    zip(
        LEVELS,
        (
            2,
            0.001,
            0.6,
            0.1,
            0.001,
            16,
            0.18,
            0.2,
            0.115,
            0.0003,
            0.1,
            1.0,
            0.001,
            0.0001,
            0.1,
        ),
        strict=True,
    )
)
CHECKPOINTS = (8, 12, 16, 20, 24, 28, 32)
SEEDS = tuple(range(123464, 123470))
REFINE_DEPTHS = (1, 2, 3, 4)
REFINE_RATES = (2000, 4500, 6000, 9000, 13500, 20250)
ALLOWED = LEVELS | {
    "init_steps": (*LEVELS["init_steps"], 3),
    "projection_lr": (*LEVELS["projection_lr"], *(v / 1e6 for v in REFINE_RATES)),
}


def resolve(changes: Mapping[str, int | float]) -> dict[str, int | float]:
    for k, v in changes.items():
        if k not in ALLOWED or type(v) not in (int, float) or v not in ALLOWED[k]:
            raise ValueError((k, v))
        if k in ("init_steps", "neighbors") and type(v) is not int:
            raise ValueError(k)
    return DEFAULT | dict(changes)


def rates(c: dict[str, float]) -> dict[str, float]:
    return dict(
        student=c["base_lr"],
        graph=c["graph_lr"],
        matrix=c["metric_lr"],
        temperature=0.0001,
        mechanism=0.001,
        context=0.001,
        ratio=0.03,
        projection=c["projection_lr"],
        head=0.001,
        gain=0.05,
    )


def winner(folder: Path) -> dict[str, int | float]:
    rows = [json.loads(x) for x in (folder / "epochs.jsonl").read_text().splitlines()]
    if [x["epoch"] for x in rows] != list(range(1, 33)):
        raise ValueError("incomplete curve")
    if not all(math.isfinite(x["adjusted"]) for x in rows):
        raise ValueError("nonfinite")
    for i in CHECKPOINTS:
        if not (folder / f"model-{i}.pt").is_file():
            raise ValueError(i)
    i = max(CHECKPOINTS, key=lambda j: rows[j - 1]["adjusted"])
    return dict(epoch=i, adjusted=rows[i - 1]["adjusted"])
