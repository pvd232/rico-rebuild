"""Render reproducible figures from the compact, checked-in VIPER evidence.

Run from the repository root: .venv/bin/python paper/render_figures.py
This script writes only figures; it does not select or score any model.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from rico.visualization import PALETTE, learning_curve, paper_style, save_figure, scores

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def render_transfer(destination: Path) -> tuple[Path, Path]:
    """Render available replicated transfer scores; HOLD remains sealed."""
    records = EXPERIMENTS / "rpe1_transfer_evidence/records"
    fits = json.loads((records / "transfer-runs.json").read_text())
    labels = {
        "source_family64": "K562 Family64",
        "target_family64": "RPE1 Family64",
        "graph_off": "K562 graph OFF",
        "graph_on": "K562 graph ON",
    }
    # The four-arm pilot has one common optimizer seed and one graph parent.
    # Do not treat the independent graph-parent replication as ridge replication.
    pilot = {}
    for key, name in labels.items():
        selected = [
            r
            for r in fits
            if r["arm"] == key and r["seed"] == 123457 and r["parent"] in (0, 123465)
        ]
        if selected:
            assert len(selected) == 1
            match = selected[0]
            selection = json.loads(
                (records / f"{match['run_id']}-selection.json").read_text()
            )
            assert selection["policy"]["tune_PD"] == match["tune_PD"]
            pilot[name] = {"TUNE": [float(match["tune_PD"])]}
    with paper_style():
        figure, ax = plt.subplots(figsize=(5.5, 2.8), layout="constrained")
        scores(ax, pilot)
        ax.set_title("RPE1 transfer | matched pilot")
        paths = save_figure(figure, destination / "rpe1_transfer")
        plt.close(figure)
    return paths


def render_nnls(destination: Path) -> tuple[Path, Path]:
    """Plot exactly the measured medians (three repetitions, solver-only)."""
    records = EXPERIMENTS / "rpe1_nnls_benchmarks/records"
    fits = json.loads((records / "nnls-benchmarks.json").read_text())
    series: dict[str, dict[float, list[float]]] = {
        name: {} for name in ("SciPy CPU", "RICO CPU", "RICO L4")
    }
    for entry in fits:
        result = json.loads((records / f"{entry['run_id']}.json").read_text())
        assert result == entry["result"]
        cells = float(result["sample_cells"])
        if result["mode"] == "cuda_benchmark":
            series["SciPy CPU"][cells] = [result["scipy_median_seconds"]]
            series["RICO L4"][cells] = [result["rico_median_seconds"]]
        else:
            series["RICO CPU"][cells] = [result["rico_median_seconds"]]
    with paper_style():
        figure, ax = plt.subplots(figsize=(4.6, 3.1), layout="constrained")
        learning_curve(
            ax,
            series,
            xlabel="Cells projected",
            ylabel="Median solve time (s)",
            log_x=True,
            log_y=True,
        )
        ticks = sorted(series["SciPy CPU"])
        ax.set_xticks(ticks, labels=[f"{int(x):,}" for x in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title("NNLS solver scaling | 2,000 genes, 21 programs")
        paths = save_figure(figure, destination / "rpe1_nnls_scaling")
        plt.close(figure)
    return paths


def _hopfield_schematic(ax: Axes) -> None:
    """Draw the verified transfer architecture, not a new model or data flow."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, label: str, color: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.012",
                facecolor=color,
                edgecolor="none",
                linewidth=0,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=7.5,
            color="white",
            linespacing=1.3,
        )

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": "#68717E",
                "lw": 1.1,
                "shrinkA": 2,
                "shrinkB": 2,
            },
        )

    box(0.02, 0.82, 0.44, 0.13, "K562 frozen graph\n128-D query features", "#3777A8")
    box(0.54, 0.82, 0.44, 0.13, "RPE1 FIT responses\n1,694 × 4,113", "#3B8D73")
    box(0.02, 0.61, 0.44, 0.12, "HGNC alignment\nFIT standardization", "#3777A8")
    box(
        0.54,
        0.61,
        0.44,
        0.12,
        "FIT dictionary → projection\n64-D donor keys",
        "#3B8D73",
    )
    arrow(0.24, 0.82, 0.24, 0.73)
    arrow(0.76, 0.82, 0.76, 0.73)
    box(0.14, 0.40, 0.67, 0.12, "Shared encoder fθ\nRPE1 FIT: KL + MSE", "#4F5570")
    arrow(0.24, 0.61, 0.32, 0.52)
    arrow(0.76, 0.61, 0.63, 0.52)
    box(
        0.14,
        0.20,
        0.67,
        0.12,
        "Cosine similarities\nTop-k (1,600), softmax τ=0.07",
        "#4F5570",
    )
    arrow(0.475, 0.40, 0.475, 0.32)
    box(0.14, 0.015, 0.67, 0.10, "Weighted RPE1 response prediction", "#3B8D73")
    arrow(0.475, 0.20, 0.475, 0.115)
    # Values are the original measured FIT residual vectors, not decoded keys.
    ax.plot([0.98, 0.995, 0.995], [0.885, 0.885, 0.065], color="#68717E", linewidth=1.0)
    arrow(0.995, 0.065, 0.81, 0.065)
    ax.text(
        0.92, 0.30, "FIT\nvalues", ha="center", va="center", fontsize=7, color="#3B8D73"
    )
    ax.set_title("A   Asymmetric Hopfield transfer", loc="left")


def render_hopfield_transfer(destination: Path) -> tuple[Path, Path]:
    """Pair the actual Hopfield transfer topology with three frozen-parent pairs."""
    records = EXPERIMENTS / "rpe1_transfer_evidence/records"
    fits = json.loads((records / "transfer-runs.json").read_text())
    pilot = [r for r in fits if r["seed"] == 123457]
    for row in pilot:
        selection = json.loads(
            (records / f"{row['run_id']}-selection.json").read_text()
        )
        assert selection["policy"]["tune_PD"] == row["tune_PD"]
    matched: dict[int, dict[str, float]] = {}
    for row in pilot:
        if row["arm"] in ("graph_on", "graph_off"):
            matched.setdefault(row["parent"], {})[row["arm"]] = row["tune_PD"]
    with paper_style():
        figure, axes = plt.subplots(
            1,
            2,
            figsize=(7.4, 3.7),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.3, 1]},
        )
        schematic, result = axes
        _hopfield_schematic(schematic)
        for i, (parent, pair) in enumerate(sorted(matched.items())):
            if pair.keys() == {"graph_off", "graph_on"}:
                result.plot(
                    [0, 1],
                    [pair["graph_off"], pair["graph_on"]],
                    marker="o",
                    color=PALETTE[i],
                    linewidth=1.2,
                    markersize=4,
                    label=f"Parent {parent}",
                )
        for name, label, color in (
            ("target_family64", "RPE1 Family64", "#525A65"),
            ("source_family64", "K562 Family64", "#999FA7"),
        ):
            reference = next(r["tune_PD"] for r in pilot if r["arm"] == name)
            result.axhline(reference, linestyle="--", color=color, linewidth=0.8)
            result.annotate(
                label,
                xy=(0.99, reference),
                xycoords=result.get_yaxis_transform(),
                xytext=(0, 3),
                textcoords="offset points",
                color=color,
                ha="right",
                va="bottom",
                fontsize=7,
            )
        result.set_xticks([0, 1], labels=["Graph OFF", "Graph ON"])
        result.set(xlim=(-0.15, 1.15), ylabel="TUNE Pearson delta")
        result.set_title(
            "B   Transfer across source parents\nHOLD pending · same target seed",
            loc="left",
        )
        result.grid(axis="y")
        result.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=6.5, ncol=3
        )
        paths = save_figure(figure, destination / "hopfield_transfer_illustration")
        plt.close(figure)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args()
    for renderer in (render_transfer, render_nnls, render_hopfield_transfer):
        for path in renderer(args.out):
            print(path)


if __name__ == "__main__":
    main()
