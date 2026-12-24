"""Composable evaluation plots; all numerical values come from the caller.

Use a scoped paper_style() and pass Matplotlib axes to each function. The
functions neither resolve artifacts nor run evaluations or select checkpoints.
"""

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

# Split identity is stable across every figure; condition colours are separate.
SPLIT_COLORS = {"TUNE": "#3777A8", "HOLD": "#C26A31"}
PALETTE = ("#3777A8", "#C26A31", "#3B8D73", "#9468A8", "#68717E", "#BD9851")


def paper_style() -> AbstractContextManager[None]:
    """Scope publication typography and vector output without global side effects."""
    return mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.labelcolor": "#252B34",
            "text.color": "#252B34",
            "xtick.color": "#525A65",
            "ytick.color": "#525A65",
            "legend.frameon": False,
            "legend.fontsize": 8,
            "grid.color": "#D9DEE4",
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def _values(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected a nonempty, finite sequence of measured values")
    return array


def scores(
    ax: Axes,
    conditions: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    metric: str = "Pearson delta",
) -> Axes:
    """Compare configurations; dots are replicates, diamonds are their means.

    Missing TUNE/HOLD measurements are shown as pending rather than as zeros.
    All values must be on the same scoring convention and target.
    """
    if not conditions:
        raise ValueError("No conditions to plot")
    present = {split for splits in conditions.values() for split in splits}
    for index, (label, splits) in enumerate(conditions.items()):
        if not splits or set(splits) - SPLIT_COLORS.keys():
            raise ValueError(f"{label}: expected TUNE and/or HOLD measurements")
        for split, offset in (("TUNE", -0.15), ("HOLD", 0.15)):
            position = index + (offset if len(present) == 2 else 0)
            if split not in present:
                continue
            if split not in splits:
                ax.text(
                    1.02,
                    position,
                    f"{split} pending",
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=7,
                    color="#68717E",
                )
                continue
            observations = _values(splits[split])
            color = SPLIT_COLORS[split]
            ax.scatter(
                observations,
                np.full(observations.size, position),
                color=color,
                alpha=0.45,
                s=18,
                zorder=2,
            )
            ax.scatter(
                float(observations.mean()),
                position,
                color=color,
                marker="D",
                edgecolors="white",
                linewidths=0.5,
                s=45,
                zorder=3,
                label=split if split not in ax.get_legend_handles_labels()[1] else None,
            )
    ax.set_yticks(range(len(conditions)), labels=list(conditions))
    ax.set_ylim(len(conditions) - 0.5, -0.5)
    for split in SPLIT_COLORS.keys() - present:
        ax.text(
            1.02,
            0.5,
            f"{split} pending",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=7,
            color="#68717E",
        )
    ax.set_xlabel(metric)
    ax.grid(axis="x")
    ax.legend(loc="best")
    return ax


def paired_effects(
    ax: Axes,
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    *,
    metric: str = "Pearson delta",
) -> Axes:
    """Rank matched observations by candidate minus baseline; no silent dropping."""
    if baseline.keys() != candidate.keys():
        raise ValueError("Paired effects require exactly the same observation IDs")
    keys = list(baseline)
    delta = _values([candidate[key] for key in keys]) - _values(
        [baseline[key] for key in keys]
    )
    ordered = np.sort(delta)
    ax.axhline(0, color="#68717E", linewidth=0.8)
    ax.scatter(
        np.arange(1, ordered.size + 1),
        ordered,
        c=np.where(ordered >= 0, PALETTE[2], PALETTE[1]),
        s=12,
    )
    ax.axhline(
        float(delta.mean()),
        color=PALETTE[0],
        linestyle="--",
        linewidth=1,
        label=f"Mean {delta.mean():+.4f}",
    )
    ax.set_xlabel("Matched observations (ranked)")
    ax.set_ylabel(f"Change in {metric}")
    ax.legend()
    ax.grid(axis="y")
    return ax


def learning_curve(
    ax: Axes,
    series: Mapping[str, Mapping[float, Sequence[float]]],
    *,
    xlabel: str = "Training examples",
    ylabel: str = "Pearson delta",
    log_x: bool = False,
    log_y: bool = False,
) -> Axes:
    """Plot replicate means and the observed min–max range, not a confidence interval."""
    if not series:
        raise ValueError("No series to plot")
    for index, (label, observations) in enumerate(series.items()):
        if not observations:
            raise ValueError(f"{label}: no observations")
        x = _values(sorted(observations))
        rows = [_values(observations[float(value)]) for value in x]
        mean = np.array([row.mean() for row in rows])
        low = np.array([row.min() for row in rows])
        high = np.array([row.max() for row in rows])
        if (log_x and (x <= 0).any()) or (log_y and (low <= 0).any()):
            raise ValueError("Log axes require positive observations")
        color = PALETTE[index % len(PALETTE)]
        ax.plot(
            x, mean, marker="o", color=color, label=label, linewidth=1.3, markersize=4
        )
        ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="both")
    ax.legend()
    return ax


def agreement(
    ax: Axes,
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    xlabel: str = "Reference",
    ylabel: str = "Candidate",
) -> Axes:
    """Show paired numeric agreement against the identity line."""
    x, y = _values(baseline), _values(candidate)
    if x.shape != y.shape:
        raise ValueError("Agreement requires the same number of observations")
    limits = (float(min(x.min(), y.min())), float(max(x.max(), y.max())))
    ax.scatter(x, y, color=PALETTE[0], alpha=0.45, s=12, rasterized=True)
    ax.plot(limits, limits, color="#68717E", linestyle="--", linewidth=0.9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def heatmap(
    ax: Axes,
    values: Sequence[Sequence[float]],
    rows: Sequence[str],
    columns: Sequence[str],
    *,
    cmap: str = "viridis",
    center: float | None = None,
) -> AxesImage:
    """Render a labeled matrix, using symmetric limits only when requested."""
    matrix = np.asarray(values, dtype=np.float64)
    if (
        not rows
        or not columns
        or matrix.shape != (len(rows), len(columns))
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Matrix must be finite and match both labeled axes")
    vmin: float | None = None
    vmax: float | None = None
    if center is not None:
        radius = float(np.abs(matrix - center).max())
        radius = max(radius, np.finfo(float).eps)
        vmin, vmax = center - radius, center + radius
    image = ax.imshow(
        matrix, cmap=cmap, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax
    )
    ax.set_xticks(range(len(columns)), labels=columns, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), labels=rows)
    return image


def save_figure(figure: Figure, path: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Save vector PDF and a high-resolution PNG preview under a common stem."""
    pdf, png = path.with_suffix(".pdf"), path.with_suffix(".png")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf, bbox_inches="tight")
    figure.savefig(png, bbox_inches="tight", dpi=dpi)
    return pdf, png
