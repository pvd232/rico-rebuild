"""Summarize the fixed two-epoch decoder probe from its Actions record."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = (
        Path(__file__).resolve().parents[1]
        / "archive/reports/direct_mil_gap/regulatory_priors"
    )
    out = root / "calibrated_decoder_probe_v1"
    run = json.loads((out / "training_probe.json").read_text())
    old = json.loads((root / "shared_decoder_full_v1/full_training.json").read_text())
    assert run["status"] == "complete" and run["protocol"]["probe_epochs"] == 2
    result = {"arms": {}}
    for label, arm in run["arms"].items():
        assert (
            arm["initial_parameter_sha256"]
            == old["arms"][label]["initial_parameter_sha256"]
        )
        assert arm["replay_verified"] and len(arm["history"]) == 2
        assert all(x["examples"] == 1703 and x["updates"] == 14 for x in arm["history"])
        item = {
            "scores": arm["after"],
            "inherited_decoder": arm["inherited_decoder"],
            "historical_free_decoder_epoch2": old["arms"][label]["history"][1][
                "scores"
            ],
        }
        if label != "decoder_control":
            off = arm["history"][-1]["mechanism_disabled"]
            item.update(
                mechanism_disabled=off,
                mechanism_effect={
                    s: arm["after"][s + "_PD"] - off[s + "_PD"]
                    for s in ("fit", "tune", "hold")
                },
                mechanism_relative_RMS=arm["history"][-1]["mechanism_relative_RMS"],
            )
        else:
            off = arm["after"]
        item["nonlinear_decoder_effect_without_mechanism"] = {
            s: off[s + "_PD"] - arm["inherited_decoder"][s + "_PD"]
            for s in ("fit", "tune", "hold")
        }
        result["arms"][label] = item
    result["real_minus_shuffled"] = {
        s: run["arms"]["real"]["after"][s + "_PD"]
        - run["arms"]["target_shuffled"]["after"][s + "_PD"]
        for s in ("fit", "tune", "hold")
    }
    result["training_streams_match"] = (
        len({a["training_stream_sha256"] for a in run["arms"].values()}) == 1
    )
    assert result["training_streams_match"]
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    colors = {
        "decoder_control": "#596676",
        "real": "#008479",
        "target_shuffled": "#b86530",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for label, arm in run["arms"].items():
        for ax, split in zip(axes[:2], ("tune", "hold")):
            ax.plot(
                [0, 1, 2],
                [arm["initial"][split + "_PD"]]
                + [h["scores"][split + "_PD"] for h in arm["history"]],
                marker="o",
                label=label.replace("_", " "),
                color=colors[label],
            )
            if label == "real":
                ax.plot(
                    [1, 2],
                    [h["mechanism_disabled"][split + "_PD"] for h in arm["history"]],
                    ls="--",
                    marker="x",
                    color=colors[label],
                    label="real, mechanism disabled",
                )
        if label != "decoder_control":
            axes[2].plot(
                [0, 1, 2],
                [50] + [100 * h["mechanism_relative_RMS"] for h in arm["history"]],
                marker="o",
                label=label.replace("_", " "),
                color=colors[label],
            )
    for ax, split in zip(axes[:2], ("TUNE", "HOLD")):
        ax.set(
            title=split,
            xlabel="Complete FIT passes",
            ylabel="Pearson delta",
            xticks=[0, 1, 2],
        )
    axes[2].set(
        title="Mechanism influence",
        xlabel="Complete FIT passes",
        ylabel="% of fixed FIT response RMS",
        xticks=[0, 1, 2],
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "Fixed two-epoch comparison: inherited linear response gains preserved"
    )
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
