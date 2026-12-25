"""Vector diagnostics for FIT reliability and matched retention experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic
from viper.storage import workflow

from rico.visualization import paper_style

REPORT_SHA = "e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231"
REPORT_RUN = "01MANASZY2W4QSMGM0FS8Z2FZ3"
COLORS = ("#347A80", "#AE8056")
INK = "#283640"
MUTED = "#66767C"
GRID = "#DCE4E4"


def panel(ax: Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", pad=12)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=3, width=0.65)
    ax.set_axisbelow(True)


def header(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.105, 0.975, title, size=17, weight="bold", color=INK, va="top")
    fig.text(0.105, 0.932, subtitle, size=9.5, color=MUTED, va="top")


def group_mask(report: Mapping[str, Any], membership: Sequence[str]) -> np.ndarray:
    names = report["perturbations"]
    if (
        report["original_tune_hold_access"]
        or len(names) != 1703
        or len(set(names)) != 1703
        or len(set(membership)) != 733
        or not set(membership) <= set(names)
    ):
        raise ValueError("Unexpected FIT diagnostic membership or scope")
    members = set(membership)
    return np.asarray([name in members for name in names], dtype=bool)


def report_values(report: Mapping[str, Any], key: str, mask: np.ndarray) -> np.ndarray:
    x = np.asarray(report["per_query"][key], dtype=float)
    if x.shape != mask.shape:
        raise ValueError(f"{key}: query axis differs")
    return x


def cohort_figure(report: Mapping[str, Any], membership: Sequence[str]) -> Figure:
    """Four linked views; this is descriptive FIT evidence, never model selection."""
    published = group_mask(report, membership)
    masks = (published, ~published)
    cohorts = ("published", "extra")
    names = ("Published 733", "Additional 970")
    half = report_values(report, "half_all", published)
    score = report_values(report, "pearson", published)
    with (
        paper_style(),
        mpl.rc_context(
            {
                "axes.titlesize": 11,
                "axes.labelsize": 9.5,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "grid.color": GRID,
                "svg.hashsalt": REPORT_SHA,
                "font.size": 9.5,
            }
        ),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2))
        fig.subplots_adjust(
            left=0.105, right=0.955, top=0.835, bottom=0.105, hspace=0.57, wspace=0.32
        )
        header(
            fig,
            "Reliability of the training phenotypes",
            "K562  ·  1,703 FIT perturbations  ·  three frozen outer folds",
        )
        for x, name, color in zip((0.105, 0.385), names, COLORS):
            fig.text(x, 0.885, "●", color=color, size=11, va="center")
            fig.text(x + 0.017, 0.885, name, color=INK, weight="normal", va="center")

        ax = axes[0, 0]
        panel(ax, "A", "Split-half concordance")
        for mask, cohort, color in zip(masks, cohorts, COLORS):
            value = np.sort(half[mask & np.isfinite(half)])
            y = np.arange(1, len(value) + 1) / len(value)
            median = float(np.median(value))
            if not np.isclose(
                median, report["metrics"]["half_all"][cohort]["quantiles"][2]
            ):
                raise ValueError("Source median differs")
            ax.step(value, y, where="post", color=color, lw=2.2)
            ax.plot([median, median], [0, 0.5], color=color, lw=1.2, ls="--")
            ax.scatter([median], [0.5], color=color, s=31, edgecolor="white", zorder=5)
            ax.text(
                median + 0.016 if cohort == "extra" else median - 0.018,
                0.42 if cohort == "extra" else 0.57,
                f"{median:.3f}",
                ha="left" if cohort == "extra" else "right",
                color=color,
                weight="bold",
            )
        ax.axhline(0.5, color=MUTED, lw=0.7, alpha=0.7)
        ax.set_xlim(min(-0.09, float(half.min()) - 0.02), 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "25", "50", "75", "100"])
        ax.set_xlabel("Split-half Pearson correlation")
        ax.set_ylabel("Cumulative perturbations, %")
        ax.grid(axis="y")

        ax = axes[0, 1]
        panel(ax, "B", "Equal cell budgets")
        budgets = np.array([20, 40, 80])
        for cohort, color, marker in zip(cohorts, COLORS, ("o", "s")):
            q = np.array(
                [report["metrics"][f"half_{n}"][cohort]["quantiles"] for n in budgets]
            )
            ax.fill_between(budgets, q[:, 1], q[:, 3], color=color, alpha=0.13, lw=0)
            ax.plot(
                budgets,
                q[:, 2],
                color=color,
                marker=marker,
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.65,
                lw=2,
            )
            for n, value in zip(budgets, q[:, 2]):
                ax.annotate(
                    f"{value:.3f}",
                    (n, value),
                    xytext=(0, 9),
                    textcoords="offset points",
                    color=color,
                    weight="normal",
                    ha="center",
                    size=8.7,
                )
        ax.set_xticks(budgets)
        ax.set_xlim(14, 87)
        ax.set_ylim(-0.025, 0.75)
        ax.set_xlabel("Cells sampled per perturbation, total")
        ax.set_ylabel("Split-half Pearson correlation")
        ax.grid(axis="y")
        ax.text(
            0.02,
            0.97,
            "Median and interquartile range",
            transform=ax.transAxes,
            color=MUTED,
            va="top",
            size=8,
        )

        ax = axes[1, 0]
        panel(ax, "C", "Reliable responses are more predictable")
        for mask, color, cohort in zip(masks[::-1], COLORS[::-1], cohorts[::-1]):
            ax.scatter(
                half[mask],
                score[mask],
                color=color,
                alpha=0.31,
                s=9,
                linewidths=0,
                zorder=2,
            )
            # Common x bins: the trend is a descriptive cohort median, not a fit.
            bins = np.linspace(-0.1, 1.0, 12)
            pts = [
                (np.median(half[m]), np.median(score[m]))
                for lo, hi in zip(bins[:-1], bins[1:])
                if (m := mask & (half >= lo) & (half < hi)).sum() >= 15
            ]
            if pts:
                trend = np.asarray(pts)
                ax.plot(
                    trend[:, 0],
                    trend[:, 1],
                    color=color,
                    lw=2.1,
                    marker="o",
                    ms=3.2,
                    zorder=4,
                )
        rho = report["metrics"]["half_all"]["all"]["spearman_score"]
        ax.text(
            0.04,
            0.94,
            f"Spearman ρ = {rho:.3f}",
            transform=ax.transAxes,
            size=9.2,
            color=INK,
            weight="normal",
            va="top",
        )
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.set_xlim(min(-0.1, float(half.min()) - 0.025), 1)
        ax.set_ylim(min(-0.2, float(score.min()) - 0.03), 1.02)
        ax.set_xlabel("Split-half Pearson correlation")
        ax.set_ylabel("Outer-FIT Pearson-Δ")
        ax.grid(axis="both")

        ax = axes[1, 1]
        panel(ax, "D", "Measured donor support")
        keys = ("pearson", "adjusted_mixture", "oracle_top1")
        labels = ("Model", "Mixture", "Best donor")
        for j, (cohort, color) in enumerate(zip(cohorts, COLORS)):
            for i, key in enumerate(keys):
                q = report["metrics"][key][cohort]["quantiles"]
                y = i + (j - 0.5) * 0.25
                ax.plot(
                    [q[1], q[3]],
                    [y, y],
                    color=color,
                    lw=5,
                    alpha=0.25,
                    solid_capstyle="round",
                )
                ax.scatter(
                    q[2], y, color=color, s=38, zorder=4, edgecolor="white", lw=0.7
                )
                ax.text(
                    q[2] + 0.035,
                    y - 0.01,
                    f"{q[2]:.3f}",
                    va="center",
                    color=color,
                    size=8.8,
                    weight="normal",
                )
        ax.set_yticks(range(3), labels=labels)
        ax.set_ylim(2.55, -0.56)
        ax.set_xlim(-0.12, 1.02)
        ax.set_xlabel("Median Pearson correlation")
        ax.grid(axis="x")
        fig.text(
            0.105,
            0.035,
            "B includes perturbations with enough cells for each budget.  Best donor in D is target-informed, not a predictor.",
            color=MUTED,
            size=8.2,
        )
        return fig


RETENTION_ORDER = ("published", "random_half", "top_half", "full")
RETENTION_FRACTIONS = dict(zip(RETENTION_ORDER, (0.0, 0.5, 0.5, 1.0)))
RETENTION_LABELS = ("Published only", "Random half", "Top-ranked half", "Full")


def retention_arms(
    rows: Sequence[Mapping[str, Any]], baseline_rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[tuple[int, int], Mapping[str, Any]]]:
    """Each arm must have exactly the same matched fold/seed pairs."""
    arms: dict[str, dict[tuple[int, int], Mapping[str, Any]]] = {}
    for row in (
        *rows,
        *[dict(r, arm="full", retained_fraction=1.0) for r in baseline_rows],
    ):
        arm = str(row["arm"])
        key = (int(row["fold"]), int(row["seed"]))
        if (
            arm not in RETENTION_FRACTIONS
            or float(row["retained_fraction"]) != RETENTION_FRACTIONS[arm]
            or key in arms.setdefault(arm, {})
        ):
            raise ValueError("Unexpected retention arm or duplicate pair")
        arms[arm][key] = row
    if (
        set(arms) != set(RETENTION_ORDER)
        or not arms["full"]
        or any(set(arm) != set(arms["full"]) for arm in arms.values())
    ):
        raise ValueError(
            "All four retention arms require identical matched folds and seeds"
        )
    return arms


def retention_figure(
    rows: Sequence[Mapping[str, Any]], baseline_rows: Sequence[Mapping[str, Any]] = ()
) -> Figure:
    """Plot matched folds and distinguish the two count-matched half-retention arms."""
    arms = retention_arms(rows, baseline_rows)
    base = arms["full"]
    x = np.arange(len(RETENTION_ORDER))

    def values(key: str) -> np.ndarray:
        array = np.asarray(
            [[float(arms[arm][pair][key]) for pair in base] for arm in RETENTION_ORDER]
        )
        if not np.isfinite(array).all():
            raise ValueError(f"{key}: nonfinite measurement")
        return array

    with (
        paper_style(),
        mpl.rc_context(
            {
                "axes.titlesize": 11,
                "axes.labelsize": 9.5,
                "grid.color": GRID,
                "svg.fonttype": "none",
            }
        ),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
        fig.subplots_adjust(left=0.075, right=0.97, top=0.73, bottom=0.25, wspace=0.38)
        header(
            fig,
            "Selective retention of additional FIT perturbations",
            "Reliability-ranked vs randomly sampled  ·  identical held-out fold membership",
        )
        for ax, letter, title, key in zip(
            axes[:2],
            "AB",
            ("Inner selection", "Outer FIT"),
            ("inner_pearson", "outer_pearson"),
        ):
            panel(ax, letter, title)
            y = values(key)
            for col in y.T:
                ax.plot(x, col, lw=0.75, alpha=0.35, color=MUTED, marker="o", ms=2)
            ax.plot(x, y.mean(1), marker="o", ms=5, lw=2.3, color=COLORS[0])
            ax.set(ylabel="Pearson-Δ", xlabel="")
            ax.grid(axis="y")
        ax = axes[2]
        panel(ax, "C", "Outer-FIT cohorts")
        for key, label, color in zip(
            ("published_pearson", "extra_pearson"), ("Published", "Additional"), COLORS
        ):
            y = values(key)
            ax.plot(x, y.mean(1), marker="o", lw=2, ms=4.5, color=color, label=label)
        ax.set(ylabel="Mean Pearson-Δ", xlabel="")
        ax.legend(loc="best")
        ax.grid(axis="y")
        for ax in axes:
            ax.set_xticks(x, labels=RETENTION_LABELS, rotation=21, ha="right")
        fig.text(
            0.075,
            0.045,
            "Thin lines: matched fold/seed scores. Thick lines: mean across matched fits.",
            color=MUTED,
            size=8.5,
        )
        return fig


def save_vector(fig: Figure, paths: Mapping[str, Path]) -> None:
    with mpl.rc_context(
        {"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": REPORT_SHA}
    ):
        fig.savefig(paths["svg"], format="svg", metadata={"Date": None})
        fig.savefig(
            paths["pdf"], format="pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        fig.savefig(paths["png"], format="png", dpi=180)
    plt.close(fig)


@diagnostic(config=DiagnosticConfig)
def visualize(context: StageContext[DiagnosticConfig]) -> None:
    raw = context.input_file("report").read_bytes()
    if hashlib.sha256(raw).hexdigest() != REPORT_SHA:
        raise ValueError("Exact FIT-strata report differs")
    member = json.loads(context.input_file("membership").read_text())["fit"]
    fig = cohort_figure(json.loads(raw), member)
    save_vector(fig, context.outputs)


def launch(root: Path, report: Path, destination: Path) -> None:
    declaration = stage(
        visualize,
        stage_id="fit_reliability_visualization",
        inputs={
            "report": input(
                "report",
                path=report.relative_to(root).as_posix(),
                data_role=DataRole.TEST,
            ),
            "membership": input(
                "membership",
                path="configs/inputs/txpert_partition.json",
                data_role=DataRole.TRAIN,
            ),
        },
        outputs={
            kind: output(
                relative_path=f"fit_reliability.{kind}", data_role=DataRole.TEST
            )
            for kind in ("svg", "pdf", "png")
        },
        reuse="never",
        file_access="declared",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="pdf", framework="numpy", seed=123465),
            root=root,
        )
        verified = api.verify_run(run=result.path)
        if result.status != "succeeded" or verified.status != "ok":
            raise RuntimeError("FIT reliability visualization did not verify")
        destination.mkdir(parents=True, exist_ok=True)
        records = {}
        for kind in ("svg", "pdf", "png"):
            raw = result.outputs[kind].read_bytes()
            path = destination / f"fit_reliability.{kind}"
            path.write_bytes(raw)
            records[kind] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        (destination / "receipt.json").write_text(
            json.dumps(
                dict(
                    run_id=verified.run_id,
                    run_path=str(result.path.relative_to(root)),
                    source_run=REPORT_RUN,
                    source_sha256=REPORT_SHA,
                    outputs=records,
                ),
                indent=2,
            )
            + "\n"
        )
        print(verified.run_id, result.path, json.dumps(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    launch(Path.cwd(), args.report.resolve(), args.destination)
