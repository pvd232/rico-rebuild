"""Read-only localization of intervention replay variability; no tolerance gate."""

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_intervention_panel as original


def difference(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    original.require(
        torch.isfinite(a).all() and torch.isfinite(b).all(),
        "Nonfinite localization tensor",
    )
    delta = a - b
    return {
        "shape": list(a.shape),
        "exact_equal": torch.equal(a, b),
        "max_absolute_error": float(delta.abs().max()) if delta.numel() else 0.0,
        "RMS_error": float(delta.square().mean().sqrt()) if delta.numel() else 0.0,
        "reference_RMS": float(a.square().mean().sqrt()) if a.numel() else 0.0,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=original.ARMS, default="early")
    parser.add_argument("--chunk-size", type=int, default=32)
    args = parser.parse_args()
    args.original, args.cache, args.stack = (
        original.frozen.control.ORIGINAL,
        original.panel.CACHE,
        original.panel.SOURCE / "stack",
    )
    args.freeze = Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json")
    args.assets, args.asset_metadata = (
        args.original / "assets/assets.npz",
        args.original / "assets/metadata.json",
    )
    args.deg, args.deg_metadata = (
        original.base.EXP / "sparse_hetero_inputs/deg_assets.npz",
        original.base.EXP / "sparse_hetero_inputs/metadata.json",
    )
    start = time.monotonic()
    data = original.prepare(args, verification=True)
    freeze = original.panel.read_json(args.out / "tune_freeze.json")
    model, folder = original.load_model(args, data, args.arm, freeze["steps"][args.arm])
    model.eval()
    state = original.tensor_state_digest(model)
    context1 = model.context(data["blocks"], data["masks"], data["edges"])
    context2 = model.context(data["blocks"], data["masks"], data["edges"])
    names = ["initial_node", "final_node"] + [
        f"layer_{j}/{name}"
        for j in range(len(model.layers))
        for name in ("pre", "gates", *["alpha_" + r for r in original.frozen.RELATIONS])
    ]
    report = {
        "context_repeat": {
            name: difference(a, b)
            for name, a, b in zip(names, context1, context2, strict=True)
        },
        "selected_checkpoint_arm": args.arm,
        "selected_checkpoint_step": freeze["steps"][args.arm],
        "same_context_encode": {},
        "prediction_repeats": {},
        "no_training": True,
        "tolerance_gate": None,
    }

    def save(stage):
        report["elapsed_seconds"] = time.monotonic() - start
        original.base.write_json(args.out / "runtime_localization.json", report)
        print("LOCALIZATION_STAGE", stage, report["elapsed_seconds"], flush=True)

    save("context")
    rows = torch.arange(data["n_nodes"], device=data["device"])
    for arm in original.ARMS:
        pairs = [
            (
                model.encode(context1, data["edges"], data["controls"], chunk, arm),
                model.encode(context1, data["edges"], data["controls"], chunk, arm),
            )
            for chunk in rows.split(args.chunk_size)
        ]
        report["same_context_encode"][arm] = difference(
            torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])
        )
        save("same_context_" + arm)
    reference = None
    for repeat in range(3):
        outputs, _, _ = original.predictions(model, args.arm, data, args.chunk_size)
        if reference is None:
            reference = outputs
        else:
            report["prediction_repeats"][str(repeat)] = {
                s: {
                    k: difference(reference[s][k], outputs[s][k])
                    for k in outputs[s]
                    if k != "perts"
                }
                for s in original.SPLITS
            }
        save("prediction_" + str(repeat))
    with np.load(data["scoring"], allow_pickle=False) as scoring:
        truth_hold = np.asarray(scoring["global_delta_hold"], np.float32)
    saved_scores = {}
    for arm in original.ARMS:
        saved_path = (
            args.out
            / "runs"
            / arm
            / str(original.SEED)
            / str(freeze["steps"][arm])
            / "hold.npz"
        )
        with np.load(saved_path, allow_pickle=False) as prediction:
            saved_scores[arm] = original.panel.pearson_rows(
                prediction["gene_delta"], truth_hold
            )
    report["saved_checkpoint_hold_PearsonDelta"] = {
        arm: float(values.mean()) for arm, values in saved_scores.items()
    }
    report["saved_early_minus_late_hold_uncertainty"] = original.paired_uncertainty(
        saved_scores["early"], saved_scores["late"]
    )
    code = args.out / "numerical_probe_code"
    code.mkdir(exist_ok=True)
    shutil.copyfile(__file__, code / "probe_localization.py")
    report["archive/provenance"] = {
        "source_sha256": original.base.sha(Path(__file__)),
        "model_source_sha256": original.base.sha(Path(original.architecture.__file__)),
        "panel_source_sha256": original.base.sha(Path(original.__file__)),
        "checkpoint_sha256": original.base.sha(folder / "model.pt"),
        "normalizers_sha256": original.base.sha(args.out / "ag_normalizers.npz"),
        "state_unchanged": state == original.tensor_state_digest(model),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "TF32": torch.backends.cuda.matmul.allow_tf32,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    save("complete")


if __name__ == "__main__":
    main()
