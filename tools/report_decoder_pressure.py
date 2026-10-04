"""Reproduce the pressure plot and verify archived short-check matching."""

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
    p = json.loads((root / "decoder_pressure_v1/pressure.json").read_text())
    r = json.loads((root / "calibrated_decoder_v1/integration.json").read_text())
    old = json.loads((root / "shared_decoder_v1/integration.json").read_text())
    comparison = {}
    for label, arm in r["arms"].items():
        before = old["arms"][label]
        assert arm["initial_parameter_sha256"] == before["initial_parameter_sha256"]
        assert arm["training_stream_sha256"] == before["training_stream_sha256"]
        assert (
            max(abs(arm["initial"][k] - before["initial"][k]) for k in arm["initial"])
            < 3e-7
        )
        assert arm["replay_verified"]
        comparison[label] = {
            "old": before["after"],
            "corrected": arm["after"],
            "delta": {s: arm["after"][s] - before["after"][s] for s in arm["after"]},
            "initial_parameters_and_streams_match": True,
            "initial_scores_match_within_3e_7": True,
        }
    (root / "decoder_pressure_v1/comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n"
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, split in zip(axes, ("fit", "tune", "hold")):
        rows = p["curves"][split]
        for kind, label, color in [
            ("linear_multiplier", "Scale current gains by 1 + fraction", "#aa6b3b"),
            ("flatten_fraction", "Equalize at current median", "#4375b0"),
            ("restore_fraction", "Restore each gain to 1", "#008a7a"),
        ]:
            selected = [
                x
                for x in rows
                if x["kind"] == kind
                and (kind != "linear_multiplier" or x["value"] >= 1)
            ]
            xx = [
                x["value"] - 1 if kind == "linear_multiplier" else x["value"]
                for x in selected
            ]
            ax.plot(
                xx,
                [x["PD"] for x in selected],
                marker="o",
                label=label,
                color=color,
                lw=2,
                ms=4,
            )
        ax.set(
            title=split.upper() + (" (all 1,703)" if split == "fit" else ""),
            xlabel="Intervention fraction",
            ylabel="Pearson delta",
        )
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "Saved checkpoint: unequal component weights explain most decoder harm"
    )
    fig.savefig(root / "decoder_pressure_v1/gain_interventions.png", dpi=160)
    plt.close(fig)
    print("Matched initial parameters, streams and scores verified; plot saved.")


if __name__ == "__main__":
    main()
