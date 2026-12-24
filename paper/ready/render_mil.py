"""Render the pinned MIL topology and observed, hash-checked composition results."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).resolve().parent
BLUE = "#24617B"
GREEN = "#397D63"
PURPLE = "#775A99"
GOLD = "#A56926"
INK = "#263543"
LIGHT = {"blue": "#E5F1F7", "green": "#E7F3EB", "purple": "#F0E9F7", "gold": "#FCF0DA"}
EDGE = {"blue": BLUE, "green": GREEN, "purple": PURPLE, "gold": GOLD}
FIELDS = ("Reactome", "CORUM", "MitoPath", "Functional", "Machinery", "RNA")


def box(
    ax: Axes,
    xy: tuple[float, float],
    size: tuple[float, float],
    title: str,
    body: str,
    color: str,
) -> None:
    """Draw a semantic module in the architecture."""
    x, y = xy
    w, h = size
    ax.add_patch(
        FancyBboxPatch(
            xy,
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.009",
            linewidth=0.75,
            edgecolor=EDGE[color],
            facecolor=LIGHT[color],
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.73,
        title,
        fontsize=8.5,
        ha="center",
        va="center",
        weight="bold",
        color=EDGE[color],
    )
    ax.text(
        x + w / 2,
        y + h * 0.34,
        body,
        fontsize=7.4,
        ha="center",
        va="center",
        color=INK,
        linespacing=1.18,
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = INK,
    *,
    style: str = "-",
) -> None:
    """Draw an input-to-output connection."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.85,
            "color": color,
            "linestyle": style,
            "shrinkA": 1,
            "shrinkB": 1,
            "mutation_scale": 8,
        },
    )


def architecture() -> None:
    """Show G-derived P7's two inference branches and privileged FIT memory."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    fig.subplots_adjust(left=0.005, bottom=0.005, right=0.995, top=0.995)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    # Three semantic columns with a common readout at the bottom.
    ax.text(
        0.16,
        0.993,
        "MEASURED FIT DATA",
        ha="center",
        va="top",
        color=GREEN,
        weight="bold",
        fontsize=8,
    )
    ax.text(
        0.50,
        0.993,
        "QUERY REPRESENTATION",
        ha="center",
        va="top",
        color=BLUE,
        weight="bold",
        fontsize=8,
    )
    ax.text(
        0.84,
        0.993,
        "MECHANISTIC READOUT",
        ha="center",
        va="top",
        color=PURPLE,
        weight="bold",
        fontsize=8,
    )
    box(
        ax,
        (0.016, 0.81),
        (0.288, 0.14),
        "Perturb-seq atlas",
        "Control cells + FIT\nperturbed cell bags",
        "green",
    )
    box(
        ax,
        (0.356, 0.81),
        (0.288, 0.14),
        "Gene identity",
        "HGNC / UniProt / GO (6,766)\n256 trainable + STRING112",
        "blue",
    )
    box(
        ax,
        (0.696, 0.81),
        (0.288, 0.14),
        "Typed process priors",
        "Reactome · CORUM · MitoCarta\nFunctional · Machinery · RNA",
        "purple",
    )
    box(
        ax,
        (0.016, 0.595),
        (0.288, 0.175),
        "State-matched responses",
        "Control cNMF → NNLS → OT\nCell residuals + FIT means\nFIT response basis",
        "green",
    )
    box(
        ax,
        (0.356, 0.575),
        (0.288, 0.195),
        "Heterogeneous graph",
        "GenePT · signed regulation\nDepMap · ENCODE cis-links\nAlphaGenome chromatin / TF\nTwo layers → 64-D message",
        "blue",
    )
    box(
        ax,
        (0.696, 0.595),
        (0.288, 0.175),
        "Role-aware exposures",
        "Typed gene–process seeds\n4,502 pooled groups\nSix rank-32 fields",
        "purple",
    )
    box(
        ax,
        (0.016, 0.375),
        (0.288, 0.175),
        "Privileged MIL teacher",
        "Projected cells + identity\nSelf-attention → bag pooling\nFrozen FIT donor keys",
        "green",
    )
    box(
        ax,
        (0.356, 0.405),
        (0.288, 0.135),
        "Gene-only query",
        "Direct identity + graph injection\n128-D normalized embedding",
        "blue",
    )
    box(
        ax,
        (0.696, 0.405),
        (0.288, 0.135),
        "Field modulation",
        "Query → 6 sigmoid gates\nScale the six process fields",
        "purple",
    )
    box(
        ax,
        (0.016, 0.195),
        (0.628, 0.135),
        "Prior-weighted response memory",
        "Query/key similarity + identity → softmax donor weights\nWeighted FIT coefficients; retained off-basis residual bank",
        "blue",
    )
    box(
        ax,
        (0.696, 0.195),
        (0.288, 0.135),
        "Six process fields",
        "Field-specific projections\nBounded contribution scale",
        "purple",
    )
    box(
        ax,
        (0.12, 0.012),
        (0.76, 0.135),
        "Shared fixed-basis response decoder",
        "Retrieved coefficients + gated process fields → gene response\nReliability-weighted off-basis donor correction → 5,000-gene prediction",
        "gold",
    )
    for x in (0.16, 0.50, 0.84):
        arrow(
            ax,
            (x, 0.81),
            (x, 0.775),
            EDGE["green" if x == 0.16 else "blue" if x == 0.50 else "purple"],
        )
    arrow(ax, (0.16, 0.595), (0.16, 0.555), GREEN)
    arrow(ax, (0.50, 0.575), (0.50, 0.545), BLUE)
    arrow(ax, (0.84, 0.595), (0.84, 0.545), PURPLE)
    # The identity branch bypasses the graph to the query input.
    ax.plot(
        [0.36, 0.331, 0.331, 0.356], [0.88, 0.88, 0.475, 0.475], color=BLUE, lw=0.85
    )
    arrow(ax, (0.331, 0.475), (0.354, 0.475), BLUE)
    arrow(ax, (0.16, 0.375), (0.16, 0.333), GREEN)
    arrow(ax, (0.50, 0.405), (0.50, 0.333), BLUE)
    arrow(ax, (0.644, 0.475), (0.696, 0.475), BLUE)
    arrow(ax, (0.84, 0.405), (0.84, 0.333), PURPLE)
    arrow(ax, (0.33, 0.195), (0.33, 0.15), BLUE)
    arrow(ax, (0.84, 0.195), (0.79, 0.15), PURPLE)
    fig.savefig(DEST / "mil_architecture.pdf", transparent=False)
    plt.close(fig)


def archive_evidence() -> tuple[
    dict[str, dict[str, float]], np.ndarray, np.ndarray, list[float]
]:
    """Check P7's archived diagnostic bytes and align all three seeds."""
    changes: list[np.ndarray] = []
    support: list[np.ndarray] = []
    fixed: list[float] = []
    display = None
    names = None
    for tag in ("P74", "P75", "P76"):
        record = json.loads((ROOT / f"experiments/p7_checkin/{tag}.json").read_text())
        with ZipFile(ROOT / f"inputs/recovered/p7/{tag}.zip") as archive:
            evidence = {r["path"]: r["sha256"] for r in record["evidence"]}
            path = next(p for p in evidence if p.endswith("gates.npz"))
            raw = archive.read(path)
            assert hashlib.sha256(raw).hexdigest() == evidence[path]
            shown = archive.read("display.json")
            assert hashlib.sha256(shown).hexdigest() == evidence["display.json"]
        scores = json.loads(shown)
        if display is None:
            display = scores
        else:
            assert scores == display
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if names is None:
                names = data["names"]
            else:
                assert np.array_equal(names, data["names"])
            assert len(names) == 82 and len(set(names)) == 82
            assert data["zero"].shape == data["support"].shape == (82, 6)
            np.testing.assert_allclose(
                data["score"].mean(), scores[tag]["tune"], atol=1e-12
            )
            changes.append((data["score"][:, None] - data["zero"]).mean(0))
            support.append(data["support"].sum(0))
            fixed.append(float((data["score"] - data["constant"]).mean()))
    assert display is not None
    return display, np.asarray(changes), np.asarray(support), fixed


def composition() -> None:
    """Render matched MIL variants and P7 field-zeroing interventions."""
    display, changes, support, fixed = archive_evidence()
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(6.5, 2.55), gridspec_kw={"width_ratios": [0.92, 1.08]}
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.22, top=0.83, wspace=0.62)
    for plot in (ax, bx):
        plot.spines[["top", "right"]].set_visible(False)
        plot.spines[["left", "bottom"]].set_color("#B2BDC5")
        plot.tick_params(labelsize=7, length=3, color="#8A98A4")
        plot.grid(axis="y" if plot is ax else "x", color="#DDE4E8", linewidth=0.6)
        plot.set_axisbelow(True)
    labels = ("G", "P6", "P7")
    keys = ("B", "P6", "P7")
    rows = np.asarray([[display[f"{k}{i}"]["hold"] for k in keys] for i in (4, 5, 6)])
    for row in rows:
        ax.plot(range(3), row, color="#A1B2BC", lw=1, marker="o", markersize=3)
    ax.plot(range(3), rows.mean(0), color=BLUE, lw=2, marker="o", markersize=5)
    for i, val in enumerate(rows.mean(0)):
        ax.text(
            i,
            val + 0.00016,
            f"{val:.4f}",
            fontsize=7,
            color=BLUE,
            ha="center",
            va="bottom",
        )
    ax.set(
        xticks=range(3),
        xticklabels=labels,
        ylabel="HOLD Pearson delta",
        ylim=(0.6318, 0.635),
    )
    ax.set_title(
        "B   Matched model composition", loc="left", weight="bold", fontsize=9, pad=9
    )
    ax.yaxis.label.set_size(8)
    effects = changes * 1e4
    y = np.arange(6)
    means = effects.mean(0)
    for i in y:
        bx.scatter(effects[:, i], np.full(3, i), color="#AAB8C0", s=10, zorder=3)
    bx.hlines(y, effects.min(0), effects.max(0), color="#8796A3", linewidth=1.2)
    bx.scatter(means, y, color=PURPLE, s=24, zorder=4)
    bx.axvline(0, color="#A0ADB6", lw=0.8)
    assert np.all(support == support[0])
    bx.set_yticks(
        y,
        [
            f"{name} ({int(num)}/82)"
            for name, num in zip(FIELDS, support[0], strict=True)
        ],
    )
    bx.invert_yaxis()
    bx.set_title(
        "C   P7 process-field knockout", loc="left", weight="bold", fontsize=9, pad=9
    )
    bx.set_xlabel(r"Full minus field-off TUNE ($10^{-4}$)", fontsize=8)
    bx.set_xlim(-0.32, 1.65)
    fig.savefig(DEST / "mil_composition.pdf")
    plt.close(fig)
    (DEST / "mil_composition.json").write_text(
        json.dumps(
            {
                "matched_hold": {
                    name: rows[:, i].tolist() for i, name in enumerate(labels)
                },
                "matched_tune": {
                    name: [display[f"{k}{i}"]["tune"] for i in (4, 5, 6)]
                    for name, k in zip(labels, keys, strict=True)
                },
                "field_order": FIELDS,
                "field_zeroing_delta_tune": changes.tolist(),
                "support_count": support.tolist(),
                "adaptive_minus_constant_tune": fixed,
                "source": "experiments/p7_checkin/P74.json,P75.json,P76.json; verified archive member bytes",
            },
            indent=2,
        )
        + "\n"
    )


def efficiency() -> None:
    """Display the independent refit and fixed-teacher cell-cap sweeps."""
    records = json.loads((ROOT / "paper/evidence/overnight/scores.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.05))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.24, top=0.83, wspace=0.40)
    for ax, prefix, counts, heading, xlabel in (
        (
            axes[0],
            "efficiency.hopfield.refit",
            [426, 852, 1277, 1703],
            "A   Hopfield refit",
            "FIT perturbations",
        ),
        (
            axes[1],
            "efficiency.inference_cell_cap",
            [1, 8, 16, 32, 64],
            "B   MIL teacher cell cap",
            "Maximum cells per bag",
        ),
    ):
        for split, color in (("hold", BLUE), ("tune", GREEN)):
            vals = [records[f"{prefix}.n{n}.{split}.pearson_delta"] for n in counts]
            ax.plot(
                range(len(counts)),
                vals,
                marker="o",
                markersize=3.5,
                linewidth=1.4,
                color=color,
                label=split.upper(),
            )
        ax.set_title(heading, loc="left", fontsize=9, weight="bold")
        ax.set_xticks(range(len(counts)), [str(n) for n in counts])
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DDE4E8", lw=0.7)
        ax.legend(loc="lower right", fontsize=7, frameon=False)
    axes[0].set_ylabel("Pearson delta", fontsize=8)
    fig.savefig(DEST / "mil_efficiency.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    architecture()
    composition()
    efficiency()
