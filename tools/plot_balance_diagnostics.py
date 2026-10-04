"""Render saved biological balance diagnostics; performs no model fitting."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = (
    Path(__file__).resolve().parents[1]
    / "archive/reports/direct_mil_integration_staged"
)
d = json.loads((ROOT / "balance_diagnostic_data.json").read_text())
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
    }
)
colors = {
    "A_control": "#687686",
    "B_balance_post": "#cf8536",
    "C_balance_pre": "#087f8c",
    "D_weak_gram": "#a85575",
}
labels = {
    "A_control": "A: control",
    "B_balance_post": "B: scale after norm",
    "C_balance_pre": "C: scale before norm",
    "D_weak_gram": "D: weaker Gram",
}


def save(fig, name):
    fig.savefig(ROOT / (name + ".svg"), bbox_inches="tight")
    path = ROOT / (name + ".svg")
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
    fig.savefig(ROOT / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), layout="constrained")
for arm in ("B_balance_post", "C_balance_pre"):
    v = d["curves"]["screen/" + arm]
    axes[0, 0].plot(
        [x["epoch"] for x in v],
        [x["geometry"]["family_interaction_ratio"] for x in v],
        label=labels[arm],
        color=colors[arm],
        lw=2,
    )
v = d["curves"]["joint/C_balance_pre"]
axes[0, 0].plot(
    [x["epoch"] for x in v],
    [x["geometry"]["family_interaction_ratio"] for x in v],
    label="C: fresh student",
    color="#203b5d",
    lw=2,
    ls="--",
)
axes[0, 0].axhline(1, color="#cccccc", lw=1)
axes[0, 0].set(
    title="Learned Family / interaction amplitude ratio", ylabel="Positive scale ratio"
)
axes[0, 0].legend(frameon=False, fontsize=9)
for arm, color in colors.items():
    v = d["curves"]["screen/" + arm]
    epoch = [x["epoch"] for x in v]
    axes[0, 1].plot(
        epoch,
        [x["losses"]["coefficient"] + x["losses"]["correlation"] for x in v],
        label=labels[arm],
        color=color,
        lw=2,
    )
    axes[1, 0].plot(
        epoch,
        [100 * x["gram_retrieval_gradient_ratio"] for x in v],
        label=labels[arm],
        color=color,
        lw=2,
    )
axes[0, 1].set(
    title="Fixed FIT probe: retrieval objective",
    ylabel="Coefficient MSE + 0.2 correlation loss",
)
axes[0, 1].legend(frameon=False, fontsize=9)
axes[1, 0].set(
    title="Matrix regularization / retrieval gradient norm",
    ylabel="Gradient norm ratio (%)",
)
for block, color in [
    ("response", "#203b5d"),
    ("family", "#087f8c"),
    ("interaction", "#cf8536"),
]:
    v = d["curves"]["joint/C_balance_pre"]
    axes[1, 1].semilogy(
        [x["epoch"] for x in v],
        [x["W_column_gradients"][block]["relative_norm"] for x in v],
        color=color,
        lw=2,
        label=block,
    )
axes[1, 1].set(
    title="Fresh C: retrieval gradient / parameter norm",
    ylabel="Relative norm in each W column block",
)
axes[1, 1].legend(frameon=False)
for ax in axes.flat:
    ax.set_xlabel("Epoch")
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.grid(axis="y", alpha=0.15)
fig.suptitle("Full176 biological balance probes — fixed FIT diagnostics", fontsize=15)
save(fig, "balance_gradients")

groups = d["profiles"]["hold"]["groups"]
bands = [groups[f"response_magnitude_Q{i}"] for i in range(1, 6)]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
x = np.arange(1, 6)
axes[0].plot(
    x, [g["PearsonDelta"]["mean"] for g in bands], color="#087f8c", marker="o", lw=2
)
for i, g in enumerate(bands, 1):
    axes[0].annotate(
        "n=" + str(g["n"]),
        (i, g["PearsonDelta"]["mean"]),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
axes[0].set(
    title="Fresh C: accuracy by response strength",
    ylabel="Mean HOLD Pearson Delta",
    ylim=(0.22, 0.82),
)
mean = np.array([g["delta_PD_vs_parent304"]["mean"] for g in bands])
ci = np.array([g["delta_PD_vs_parent304"]["paired_normal95"] for g in bands])
axes[1].errorbar(
    x,
    mean,
    yerr=np.stack((mean - ci[:, 0], ci[:, 1] - mean)),
    color="#087f8c",
    fmt="o",
    capsize=4,
    lw=1.5,
)
axes[1].axhline(0, color="#7d8791", lw=1)
axes[1].set(
    title="Change versus ungated full304",
    ylabel="Mean paired PD change; descriptive 95% interval",
)
for ax in axes[:2]:
    ax.set_xticks(x, [f"Q{i}" for i in x])
    ax.set_xlabel("Observed RMS bands, boundaries from FIT")
con = d["error_concentration"]
net = d["summary"]["parent"]["HOLD_PD"]
net = next(r["HOLD_PD"] for r in d["rows"] if r["phase"] == "joint") - net
values = [
    con["top5_aggregate_PD_contribution"],
    net - con["top5_aggregate_PD_contribution"],
    net,
]
axes[2].bar(
    ["Top 5 gains", "Other 268", "Net 273"],
    values,
    color=["#087f8c", "#a85575", "#203b5d"],
    width=0.6,
)
axes[2].axhline(0, color="#7d8791", lw=1)
for i, v in enumerate(values):
    axes[2].annotate(
        f"{v:+.5f}",
        (i, v),
        xytext=(0, 6 if v >= 0 else -14),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
axes[2].set(
    title="Recovery is concentrated",
    ylabel="Contribution to aggregate HOLD PD change",
    ylim=(-0.0014, 0.006),
)
for ax in axes:
    ax.grid(axis="y", alpha=0.15)
fig.suptitle("Error profile: 273 HOLD perturbations, one seed", fontsize=15)
save(fig, "balance_errors")
