"""Plot the native state-matching comparison from its verified citation export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from viper import api, execution
from viper.artifacts import artifact, artifact_reference
from viper.authoring import input, plan, stage
from viper.config import DiagnosticConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from rico.experiments.state_matching_summary import (
    METRIC_IDS,
    expected_values,
    export_citations,
)
from rico.visualization import paper_style

INK = "#283640"
TEAL = "#347A80"
PLUM = "#81739B"
GOLD = "#AE8056"


def cited_values(citations: dict[str, Any]) -> tuple[str, dict[str, float]]:
    if set(citations) != set(METRIC_IDS):
        raise ValueError("Incomplete state-matching citations")
    runs = {v["run_id"] for v in citations.values()}
    if len(runs) != 1 or any(
        not v["citation"]["digest"] or not v["measurement"]["sha256"]
        for v in citations.values()
    ):
        raise ValueError("Citation identity differs")
    return str(next(iter(runs))), {k: float(v["value"]) for k, v in citations.items()}


def figure(run_id: str, values: dict[str, float]) -> Figure:
    with paper_style():
        fig = plt.figure(figsize=(10.2, 4.9))
        grid = fig.add_gridspec(
            1,
            2,
            width_ratios=(1, 1.15),
            left=0.10,
            right=0.95,
            top=0.72,
            bottom=0.23,
            wspace=0.50,
        )
        a = fig.add_subplot(grid[0, 0])
        b = fig.add_subplot(grid[0, 1])
        fig.text(
            0.10,
            0.94,
            "What does state matching contribute?",
            fontsize=17,
            weight="bold",
            color=INK,
        )
        fig.text(
            0.10,
            0.88,
            "Matched FIT folds · three seeds · fixed evaluation truth",
            fontsize=10,
            color=INK,
        )
        a.set_title("A  Response bank and basis", loc="left", pad=13, weight="bold")
        scores = [
            values[k] for k in ("state_ot", "state_global_fixed", "state_global_refit")
        ]
        colors = (TEAL, GOLD, PLUM)
        spread = max(max(scores) - min(scores), 0.005)
        a.set_ylim(min(scores) - spread * 0.35, max(scores) + spread * 0.45)
        for x, score, color in zip(range(3), scores, colors, strict=True):
            a.scatter(x, score, s=64, color=color, zorder=3)
            a.annotate(
                f"{score:.5f}",
                (x, score),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=9,
            )
        a.plot(range(3), scores, color="#c2cbce", lw=1.1, zorder=1)
        a.set_xticks(
            range(3),
            [
                "OT residuals\nOT basis",
                "Global residuals\nOT basis",
                "Global residuals\nGlobal basis",
            ],
        )
        a.tick_params(axis="x", labelsize=8.5)
        a.set_ylabel("Outer-FIT Pearson-Δ")
        a.set_xlim(-0.35, 2.35)
        a.grid(axis="y", color="#DCE4E4", lw=0.7)
        b.set_title("B  Paired contributions", loc="left", pad=13, weight="bold")
        b.axvline(0, color="#9AA8AB", lw=1)
        gains = []
        limits = []
        for y, k, color in zip(
            (2, 1, 0), ("residual", "basis", "total"), colors, strict=True
        ):
            gain = values[f"state_{k}_gain"]
            lo = values[f"state_{k}_low"]
            hi = values[f"state_{k}_high"]
            gains.append(gain)
            limits.extend((lo, hi, 0))
            b.plot([lo, hi], [y, y], lw=2, color=color)
            b.scatter(gain, y, s=55, color=color, zorder=3)
        pad = max(max(limits) - min(limits), 0.005) * 0.20
        b.set_xlim(min(limits) - pad, max(limits) + pad)
        b.set_ylim(-0.6, 2.6)
        b.set_yticks([2, 1, 0], ["Residual effect", "Basis effect", "Total effect"])
        b.set_xlabel("Pearson-Δ gain")
        b.grid(axis="x", color="#DCE4E4", lw=0.7)
        fig.text(
            0.54,
            0.105,
            f"Total: {gains[-1]:+.5f} · 95% paired interval [{values['state_total_low']:+.5f}, {values['state_total_high']:+.5f}]",
            fontsize=8.5,
            color=INK,
        )
        fig.text(
            0.10,
            0.033,
            f"Verified VIPER aggregate: {run_id}",
            fontsize=8,
            color="#66767C",
        )
        return fig


@diagnostic(config=DiagnosticConfig)
def render(context: StageContext[DiagnosticConfig]) -> None:
    citations = json.loads(context.input_file("citations").read_text())
    run_id, values = cited_values(citations)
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


def launch(root: Path, run_id: str, destination: Path) -> str:
    destination.mkdir(parents=True, exist_ok=True)
    packet = destination / "citations.json"
    cites = export_citations(root, run_id, packet)
    report = artifact(run_id, "report", stage="aggregate_state_matching", root=root)
    _, values = cited_values(cites)
    expected = expected_values(json.loads(report.read_bytes()))
    if any(values[k].hex() != expected[k].hex() for k in values):
        raise ValueError("Figure citations disagree with native aggregate")
    declaration = stage(
        render,
        stage_id="state_matching_citation_figure",
        inputs={
            "citations": input(
                "citations",
                path=packet.relative_to(root).as_posix(),
                data_role=DataRole.TEST,
            )
        },
        outputs={
            k: output(relative_path=f"state_matching.{k}", data_role=DataRole.TEST)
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
        raise RuntimeError("Native state-matching figure did not verify")
    receipts = {}
    for k in ("svg", "pdf", "png"):
        target = destination / f"state_matching.{k}"
        v = result.outputs[k]
        target.write_bytes(v.read_bytes())
        ref = artifact_reference(v.pointer.run, v.pointer.artifact, root=root)
        receipts[k] = dict(
            run_id=checked.run_id,
            pointer=v.pointer.model_dump(mode="json"),
            sha256=ref.sha256,
            bytes=ref.bytes,
        )
        print(
            "STATE_MATCHING_FIGURE",
            checked.run_id,
            k,
            hashlib.sha256(target.read_bytes()).hexdigest(),
            flush=True,
        )
    (destination / "native-receipts.json").write_text(
        json.dumps(receipts, indent=2) + "\n"
    )
    return checked.run_id
