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
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from rico.visualization import learning_curve, paper_style, save_figure, scores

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args()
    for renderer in (render_transfer, render_nnls):
        for path in renderer(args.out):
            print(path)


if __name__ == "__main__":
    main()
