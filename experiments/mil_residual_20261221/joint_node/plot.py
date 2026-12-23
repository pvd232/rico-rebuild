"""Render learning curves from training logs verified against the paired benchmark."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt

COLORS = {"zero": "#57697E", "response": "#C25F21", "joint": "#007A75"}
LABELS = {"zero": "Zero fill", "response": "Response only", "joint": "Joint"}
INK = "#102F47"


def main(root: Path) -> None:
    results = json.loads((root / "eval/summary.json").read_bytes())
    seeds = results["provenance"]["seeds"]
    assert seeds == [123464, 123465, 123466]
    stats = results["provenance"]["fits"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.65))
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.21, top=0.74, wspace=0.27)
    fig.text(
        0.017, 0.906, "Training with whole-node masking", fontsize=19, weight="bold"
    )
    fig.text(
        0.017,
        0.836,
        "Means across three matched seeds. Shading spans the lowest and highest seed at each epoch.",
        fontsize=11,
    )
    for arm, color in COLORS.items():
        curves = []
        for seed in seeds:
            tag = f"{arm}_{seed}"
            blob = (root / f"results/{tag}/train.log").read_bytes()
            assert hashlib.sha256(blob).hexdigest() == stats[tag]["train_log"]
            rows = [
                json.loads(line[4:])
                for line in blob.splitlines()
                if line.startswith(b"MIL ")
            ]
            assert [row["epoch"] for row in rows] == list(range(1, 17))
            curves.append(
                [
                    [r["metrics"]["pearson_delta"], r["losses"]["link_loss"]]
                    for r in rows
                ]
            )
        for i, ax in enumerate(axes):
            if arm == "zero" and i == 1:
                continue
            v = np.asarray(curves)[:, :, i]
            x = np.arange(1, 17)
            ax.fill_between(x, v.min(0), v.max(0), alpha=0.13, color=color, lw=0)
            ax.plot(x, v.mean(0), lw=2.4, color=color, label=LABELS[arm])
            ax.scatter(16, v.mean(0)[-1], s=30, color=color)
    for ax, title in zip(
        axes,
        [
            "TUNE correlation before residual adjustment",
            "FIT link cross-entropy before weighting",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=12, color=INK, fontsize=12, weight="bold")
        ax.grid(axis="y", color="#DAE3E9", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_xlabel("Epoch")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.margins(x=0.02, y=0.10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        frameon=False,
        ncol=3,
    )
    fig.savefig("training.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
