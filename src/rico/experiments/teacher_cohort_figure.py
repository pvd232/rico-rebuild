"""Render the teacher-cohort diagnostic from resolved Viper citations only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from viper import api, execution
from viper.artifacts import artifact
from viper.authoring import input, plan, stage
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from rico.experiments.teacher_cohort_summary import METRIC_IDS, export_citations
from rico.visualization import paper_style

INK = "#283640"
TEAL = "#347A80"
PLUM = "#81739B"
GOLD = "#AE8056"


def citation_values(citations: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Read only the immutable catalog-citation export for the figure."""
    if set(citations) != set(METRIC_IDS):
        raise ValueError("Incomplete Viper citations")
    runs = {c["run_id"] for c in citations.values()}
    if len(runs) != 1 or any(
        not c["citation"]["digest"] or not c["measurement"]["sha256"]
        for c in citations.values()
    ):
        raise ValueError("Citations differ in origin or lack immutable references")
    values = {key: float(c["value"]) for key, c in citations.items()}
    return str(next(iter(runs))), values


def cited_values(
    citations: dict[str, Any], report: dict[str, Any]
) -> tuple[str, dict[str, float]]:
    run_id, values = citation_values(citations)
    expected = dict(
        zip(
            METRIC_IDS,
            [
                report["arms"][arm]["outer"]
                for arm in (
                    "published",
                    "full",
                    "additional",
                    "mean_published",
                    "mean_full",
                )
            ]
            + [
                report["contrasts"]["mil_gain"]["value"],
                report["contrasts"]["mean_gain"]["value"],
                report["contrasts"]["interaction"]["value"],
                *report["contrasts"]["interaction"]["interval"],
            ],
            strict=True,
        )
    )
    if any(values[k].hex() != float(expected[k]).hex() for k in values):
        raise ValueError("Citation packet and native aggregate report disagree")
    return run_id, values


def figure(run_id: str, values: dict[str, float]) -> Figure:
    with paper_style():
        fig = plt.figure(figsize=(10.2, 5.1))
        grid = fig.add_gridspec(
            1,
            2,
            width_ratios=(1.45, 1),
            left=0.10,
            right=0.95,
            top=0.74,
            bottom=0.20,
            wspace=0.48,
        )
        ax = fig.add_subplot(grid[0, 0])
        bx = fig.add_subplot(grid[0, 1])
        fig.text(
            0.10,
            0.94,
            "Does cell-level variation make weak training examples useful?",
            fontsize=16,
            weight="bold",
            color=INK,
        )
        fig.text(
            0.10,
            0.88,
            "Three matched FIT folds · three seeds · original TUNE and HOLD sealed",
            fontsize=10,
            color=INK,
        )
        ax.set_title(
            "A   Training cohort and teacher", loc="left", weight="bold", pad=14
        )
        for prefix, color, label in (
            ("mil", TEAL, "Cell-bag teacher"),
            ("mean", PLUM, "Population-mean teacher"),
        ):
            y = [values[f"cohort_{prefix}_published"], values[f"cohort_{prefix}_full"]]
            ax.plot([0, 2], y, marker="o", lw=2.2, color=color, label=label, zorder=3)
            for x, score in zip((0, 2), y, strict=True):
                ax.annotate(
                    f"{score:.5f}",
                    (x, score),
                    xytext=(0, 9 if prefix == "mil" else -15),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    fontsize=9,
                )
        extra = values["cohort_mil_additional"]
        ax.scatter(
            [1],
            [extra],
            color=GOLD,
            marker="D",
            s=54,
            zorder=4,
            label="Additional-only cell bag",
        )
        ax.annotate(
            f"{extra:.5f}",
            (1, extra),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=GOLD,
            fontsize=9,
        )
        ax.set_xticks(
            [0, 1, 2], ["Published\n733", "Additional\n970", "All FIT\n1,703"]
        )
        ax.set_xlim(-0.30, 2.30)
        ax.set_ylabel("Outer-FIT Pearson-Δ")
        ax.grid(axis="y", color="#DCE4E4", lw=0.7)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.015, 0.08),
            frameon=False,
            ncol=1,
            fontsize=9,
        )
        bx.set_title(
            "B   Effect of adding the weaker cohort", loc="left", weight="bold", pad=14
        )
        mg = values["cohort_mil_gain"]
        pg = values["cohort_mean_gain"]
        interaction = values["cohort_teacher_interaction"]
        lo, hi = (
            values["cohort_teacher_interaction_low"],
            values["cohort_teacher_interaction_high"],
        )
        bx.axvline(0, lw=1, color="#8D9B9E", zorder=0)
        for y, gain, color in ((2, mg, TEAL), (1, pg, PLUM)):
            bx.plot([0, gain], [y, y], color=color, lw=2)
            bx.scatter(gain, y, color=color, s=45, zorder=3)
        bx.plot([lo, hi], [0, 0], color=INK, lw=2)
        bx.scatter(interaction, 0, color=INK, s=50, zorder=3)
        bx.set_yticks(
            [2, 1, 0], ["Cell-bag gain", "Mean-only gain", "Difference in gains"]
        )
        bx.set_ylim(-0.6, 2.6)
        bx.set_xlabel("Change in outer-FIT Pearson-Δ")
        bx.grid(axis="x", color="#DCE4E4", lw=0.7)
        fig.text(
            0.55,
            0.085,
            f"Interaction: {interaction:+.5f} · paired 95% interval [{lo:+.5f}, {hi:+.5f}]",
            fontsize=9,
            color=INK,
        )
        fig.text(
            0.10,
            0.025,
            f"Verified VIPER aggregate: {run_id}",
            fontsize=8,
            color="#66767C",
        )
        return fig


@diagnostic(config=DiagnosticConfig)
def render(context: StageContext[DiagnosticConfig]) -> None:
    citations = json.loads(context.input_file("citations").read_text())
    run_id, values = citation_values(citations)
    fig = figure(run_id, values)
    with mpl.rc_context(
        {"pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": run_id}
    ):
        fig.savefig(context.outputs["svg"], metadata={"Date": None})
        fig.savefig(
            context.outputs["pdf"], metadata={"CreationDate": None, "ModDate": None}
        )
        fig.savefig(context.outputs["png"], dpi=180)
    plt.close(fig)


def launch(root: Path, run_id: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    citations = destination / "citations.json"
    export_citations(root, run_id, citations)
    # Diagnostic results cannot be stored inputs of another Viper computation.
    # Authenticate the exported citations against the report here, then the
    # pure figure diagnostic consumes only that immutable citation export.
    report = artifact(run_id, "report", stage="aggregate_teacher_cohort", root=root)
    cited_values(json.loads(citations.read_text()), json.loads(report.read_bytes()))
    declaration = stage(
        render,
        stage_id="teacher_cohort_citation_figure",
        inputs={
            "citations": input(
                "citations",
                path=citations.relative_to(root).as_posix(),
                data_role=DataRole.TEST,
            ),
        },
        outputs={
            k: output(relative_path=f"teacher_cohort.{k}", data_role=DataRole.TEST)
            for k in ("svg", "pdf", "png")
        },
        reuse="never",
        file_access="declared",
    )
    result = execution.run(
        plan(stage=declaration, output="svg", framework="numpy", seed=123465), root=root
    )
    checked = api.verify_run(run=result.path)
    if result.status != "succeeded" or checked.status != "ok":
        raise RuntimeError("Unverified citation-driven figure")
    for key in ("svg", "pdf", "png"):
        target = destination / f"teacher_cohort.{key}"
        target.write_bytes(result.outputs[key].read_bytes())
        print(
            "TEACHER_COHORT_FIGURE",
            checked.run_id,
            key,
            hashlib.sha256(target.read_bytes()).hexdigest(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    launch(Path.cwd(), args.run, args.destination.resolve())
