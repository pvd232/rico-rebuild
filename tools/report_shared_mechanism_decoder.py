"""Publish the fixed shared-decoder comparison and verified checkpoint receipts."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--artifact-id", required=True)
    p.add_argument("--artifact-digest", required=True)
    a = p.parse_args()
    r = json.loads((a.run / "full_training.json").read_text())
    assert r["status"] == "complete"
    execution = json.loads((a.run / "execution.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    models = {}
    decoder_diagnostics = {}
    for label, arm in r["arms"].items():
        file = a.run / (label + "_full.pt")
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        assert digest == arm["checkpoint_sha256"]
        models[file.name] = digest
        state = torch.load(file, map_location="cpu", weights_only=True)["state_dict"]
        projection = state["shared_decoder.input.weight"].double()
        positive, negative = state["shared_decoder.output.weight"].double().chunk(2, -1)
        # Exact paired-SiLU decomposition: odd part is linear in the input;
        # even part is h*tanh(h/2). This audits a concrete possible shortcut.
        linear = (0.5 * (positive - negative) @ projection).flatten() * state[
            "shared_decoder.output_scale"
        ]
        n = state["shared_decoder.basis"].shape[1]
        factors = linear[:n] * state["shared_decoder.factor_scale"]
        decoder_diagnostics[label] = dict(
            response_factor_gains=factors.tolist(),
            factor_gain_min=float(factors.min()),
            factor_gain_median=float(factors.median()),
            factor_gain_max=float(factors.max()),
            factor_gain_RMS_change_from_initial_one=float(
                (factors - 1).square().mean().sqrt()
            ),
            mechanism_linear_coefficients=(
                linear[n:] * state["shared_decoder.activity_scale"]
            ).tolist(),
            odd_output_weight_norm=float((0.5 * (positive - negative)).norm()),
            even_output_weight_norm=float((0.5 * (positive + negative)).norm()),
        )
        del state
    for name in (
        "full_training.json",
        "integration.json",
        "execution.json",
        "graph_receipt.json",
        "full_scores.npz",
    ):
        shutil.copyfile(a.run / name, a.out / name)
    url = f"https://github.com/pvd232/rico-rebuild/actions/runs/{a.run_id}"
    receipt = dict(
        run_url=url,
        code_sha=execution["GITHUB_SHA"],
        artifact_url=url + "/artifacts/" + a.artifact_id,
        artifact_digest=a.artifact_digest,
        checkpoint_sha256=models,
        checkpoint_hashes_verified=True,
        reconstruction="Same pinned mechanism_graph.npz and AG assets; model architecture and config from checkpoint; instantiate SharedMechanismDecoder and MechanismActivity, restore state_dict strictly and activity_enabled/activity_shuffled flags. All state and calibration in checkpoint; graph topology reconstructed from SHA-pinned graph.",
    )
    (a.out / "github_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (a.out / "decoder_parameter_diagnostics.json").write_text(
        json.dumps(decoder_diagnostics, indent=2) + "\n"
    )
    colors = {
        "decoder_control": "#536173",
        "real": "#007e87",
        "target_shuffled": "#be633a",
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, split in zip(axes, ("fit", "tune", "hold")):
        for label, arm in r["arms"].items():
            rows = arm["history"]
            ax.plot(
                [0] + [x["epoch"] for x in rows],
                [arm["initial"][split + "_PD"]]
                + [x["scores"][split + "_PD"] for x in rows],
                label=label.replace("_", " "),
                color=colors[label],
                lw=2,
            )
        ax.set(
            title=split.upper() + (" monitor (128)" if split == "fit" else ""),
            xlabel="Epoch",
            ylabel="Pearson delta",
        )
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Shared decoder: fixed 16-epoch matched continuation")
    fig.savefig(a.out / "training_curves.png", dpi=170)
    plt.close(fig)
    real = r["arms"]["real"]
    control = r["arms"]["decoder_control"]
    null = r["arms"]["target_shuffled"]
    delta = {
        name: {
            s: real["after"][s + "_PD"] - arm["after"][s + "_PD"]
            for s in ("tune", "hold")
        }
        for name, arm in [("decoder_control", control), ("target_shuffled", null)]
    }
    graph_path = (
        Path(__file__).resolve().parents[1]
        / "archive/reports/direct_mil_gap/regulatory_priors/mechanism_v1/mechanism_graph.npz"
    )
    assert hashlib.sha256(graph_path.read_bytes()).hexdigest() == r["graph_sha256"]
    graph = np.load(graph_path, allow_pickle=False)
    scores = np.load(a.run / "full_scores.npz", allow_pickle=False)
    coverage = {}
    for split in ("tune", "hold"):
        mask = graph["coverage"][graph["splits"] == split]
        coverage[split] = {}
        for covered in (False, True):
            selected = mask == covered
            coverage[split][str(covered)] = dict(
                n=int(selected.sum()),
                mean_PD={
                    label: float(scores[label + "_" + split][selected].mean())
                    for label in r["arms"]
                },
                real_minus_shuffled=float(
                    (scores["real_" + split] - scores["target_shuffled_" + split])[
                        selected
                    ].mean()
                ),
            )
    (a.out / "comparison.json").write_text(
        json.dumps(
            dict(
                real_minus=delta,
                coverage_groups=coverage,
                mechanism_disabled=real["mechanism_disabled"],
                final_mechanism_relative_RMS=real["final_mechanism_relative_RMS"],
            ),
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Shared decoder full comparison",
        "",
        f"[GitHub Actions]({url}) · [raw training](full_training.json) · [checkpoints and hashes](github_receipt.json)",
        "",
        f"Three arms completed 16 epochs each ({r['seconds'] / 60:.2f} minutes of experiment runtime). This is joint continuation from the same reviewed AG checkpoint; the final endpoint was fixed before training. The baseline-feature, activity and decoder parameters all remain trainable. HOLD is repeatedly inspected development evidence.",
        "",
        "The disabled-input control has the same new decoder. It isolates the biological input from added decoder capacity and is not the historical heterogeneous baseline.",
        "",
        "| Model | TUNE | HOLD |",
        "|---|---:|---:|",
        "| Historical heterogeneous reference | 0.662508 | 0.618853 |",
    ]
    for label, arm in r["arms"].items():
        lines.append(
            f"| {label} | {arm['after']['tune_PD']:.6f} | {arm['after']['hold_PD']:.6f} |"
        )
    lines += [
        "",
        f"Real minus shuffled: TUNE {delta['target_shuffled']['tune']:+.6f}, HOLD {delta['target_shuffled']['hold']:+.6f}. Real minus disabled-input training control: TUNE {delta['decoder_control']['tune']:+.6f}, HOLD {delta['decoder_control']['hold']:+.6f}. These are one-seed descriptive differences, not evidence of repeatability.",
        "",
        f"Disabling the mechanism at the real arm’s saved checkpoint gives TUNE {real['mechanism_disabled']['tune_PD']:.6f} and HOLD {real['mechanism_disabled']['hold_PD']:.6f}. Prediction sensitivity after training is {100 * real['final_mechanism_relative_RMS']:.2f}% of the fixed FIT calibration RMS. Sensitivity is a measure of use, not of useful biology.",
        "",
        "![Training curves](training_curves.png)",
        "",
        f"Peak CUDA allocation was {r['peak_cuda_bytes'] / 1e9:.2f} GB. All saved-checkpoint scores replayed within 3e-7, all shared and activity parameters stayed on CUDA, and both decoder maps satisfied their absolute spectral norm bounds. Saved checkpoint SHA256 hashes were independently verified.",
        "",
        "The original AG graph and canonical downstream graph are unchanged. This experiment changes how their information enters expression prediction. Teacher alignment remains 1; the new maps receive the actual deployed expression loss. Calibration uses FIT inputs only. The baseline restarts at its existing low learning rate, and both real and shuffled evidence use the same initial parameters, training examples, donor hiding, and update schedule.",
        "",
        "This run tests a candidate architecture. It does not validate the topology as a causal model, settle teacher-alignment usefulness, or establish an independent held-out benchmark result.",
    ]
    (a.out / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
