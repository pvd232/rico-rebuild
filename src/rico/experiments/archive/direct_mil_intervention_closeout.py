"""Measured numerical closeout of completed intervention fits; no retraining."""
from __future__ import annotations
import argparse
import json
import os
import platform
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_intervention_panel as original

base, panel = original.base, original.panel
TOLERANCE = 1e-5
SCORE_TOLERANCE = 1e-6


def compare(left, right, truths):
    report = {}
    for split in original.SPLITS:
        original.require(set(left[split]) == set(right[split]), "Numerical comparison schema changed")
        np.testing.assert_array_equal(left[split]["perts"], right[split]["perts"])
        errors = {k: float(np.max(np.abs(left[split][k] - right[split][k]))) for k in left[split] if k != "perts"}
        original.require(all(np.isfinite(v) for v in errors.values()), "Nonfinite comparison")
        before = float(panel.pearson_delta(left[split]["gene_delta"], truths[split]))
        after = float(panel.pearson_delta(right[split]["gene_delta"], truths[split]))
        report[split] = {"max_absolute_errors": errors, "reference_PearsonDelta": before,
                         "comparison_PearsonDelta": after, "PearsonDelta_change": after - before}
    return report


@torch.no_grad()
def late_diagnostics(model, data, args, truths):
    reference, geometry, weights = original.predictions(model, "late", data, args.chunk_size)
    repeated, _, _ = original.predictions(model, "late", data, args.chunk_size)
    suppressed, suppressed_geometry, suppressed_weights = original.predictions(model, "late", data, args.chunk_size, 0.)
    context = model.context(data["blocks"], data["masks"], data["edges"])
    rows = torch.arange(data["n_nodes"], device=data["device"])
    same_context_error, same_context_exact = 0., True
    for chunk in rows.split(args.chunk_size):
        left = model.encode(context, data["edges"], data["controls"], chunk, "late", message_scale=1.)
        right = model.encode(context, data["edges"], data["controls"], chunk, "late", message_scale=0.)
        same_context_error = max(same_context_error, float((left - right).abs().max()))
        same_context_exact = same_context_exact and torch.equal(left, right)
    generator = torch.Generator(device=data["device"]).manual_seed(original.SEED + 811)
    permutation = torch.randperm(data["n_nodes"], device=data["device"], generator=generator)
    shuffled = {**data, "blocks": {k: v[permutation] for k, v in data["blocks"].items()},
                "masks": {k: v[permutation] for k, v in data["masks"].items()}}
    permuted = original.predictions(model, "late", shuffled, args.chunk_size)
    after_shuffle, _, _ = original.predictions(model, "late", data, args.chunk_size)
    numerical = {"baseline_repeat": compare(reference, repeated, truths),
                 "message_scale_zero": compare(reference, suppressed, truths),
                 "baseline_after_AG_shuffle": compare(reference, after_shuffle, truths),
                 "same_context_encode_max_error": same_context_error, "same_context_exact": same_context_exact,
                 "tolerance": TOLERANCE, "score_tolerance": SCORE_TOLERANCE}
    base.write_json(args.out / "late_numerical_closeout.json", numerical)
    original.require(same_context_exact and same_context_error == 0., "Late message scale changes same-context encoding")
    for name in ("baseline_repeat", "message_scale_zero", "baseline_after_AG_shuffle"):
        original.require(all(v <= TOLERANCE for split in numerical[name].values()
                             for v in split["max_absolute_errors"].values()), "Closeout replay exceeds declared tolerance: " + name)
        original.require(all(abs(split["PearsonDelta_change"]) <= SCORE_TOLERANCE for split in numerical[name].values()), "Closeout score change exceeds declared tolerance: " + name)
    report = {"geometry": geometry, "mechanism": original.mechanism_diagnostics(model, "late", data, reference),
              "numerical_checks": numerical, "lesions": {},
              "interpretation": "Inference lesions measure reliance, not causality; all donors recomputed. Exact same-context scale invariance checked separately from full numerical replay."}
    no_graph = original.predictions(model, "late", {**data, "edges": original.empty_edges(data)}, args.chunk_size)
    for name, result in (("AG_gene_assignment_permuted", permuted), ("intervention_transmission_removed", (suppressed, suppressed_geometry, suppressed_weights)), ("all_graph_messages_removed", no_graph)):
        outputs, changed_geometry, changed_weights = result
        report["lesions"][name] = {"geometry": changed_geometry, "splits": {}}
        folder = args.out / "diagnostic_predictions" / "late" / name
        folder.mkdir(parents=True, exist_ok=True)
        for split in original.SPLITS:
            a, b = reference[split], outputs[split]
            before, after = panel.pearson_delta(a["gene_delta"], truths[split]), panel.pearson_delta(b["gene_delta"], truths[split])
            row = {"reference_PearsonDelta": float(before), "lesion_PearsonDelta": float(after), "PearsonDelta_change": float(after - before),
                   "donor_weight_mean_row_L1_change": float((weights[split] - changed_weights[split]).abs().sum(1).mean()),
                   "coefficient_mean_row_L2_change": float(np.linalg.norm(a["coefficients"] - b["coefficients"], axis=1).mean()),
                   "gene_prediction_RMS_change": float(np.sqrt(np.mean((a["gene_delta"] - b["gene_delta"]) ** 2))),
                   "identity_mean_row_L2_change": float(np.linalg.norm(a["identity_z"] - b["identity_z"], axis=1).mean()),
                   "query_mean_row_L2_change": float(np.linalg.norm(a["student_query"] - b["student_query"], axis=1).mean())}
            report["lesions"][name]["splits"][split] = row
            np.savez_compressed(folder / (split + ".npz"), **b)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=32)
    args = parser.parse_args()
    args.original, args.cache, args.stack = original.frozen.control.ORIGINAL, panel.CACHE, panel.SOURCE / "stack"
    args.freeze = Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json")
    args.assets, args.asset_metadata = args.original / "assets/assets.npz", args.original / "assets/metadata.json"
    args.deg, args.deg_metadata = base.EXP / "sparse_hetero_inputs/deg_assets.npz", base.EXP / "sparse_hetero_inputs/metadata.json"
    freeze_path = args.out / "tune_freeze.json"
    freeze_sha, freeze = base.sha(freeze_path), panel.read_json(freeze_path)
    results = {a: {str(s): panel.read_json(args.out / "runs" / a / str(original.SEED) / str(s) / "result.json") for s in original.STEPS} for a in original.ARMS}
    steps = {a: max(original.STEPS, key=lambda s: results[a][str(s)]["tune_PearsonDelta"]) for a in original.ARMS}
    selected = {a: results[a][str(steps[a])] for a in original.ARMS}
    original.require(freeze["steps"] == steps and freeze["selected_arm"] == max(("late", "early"), key=lambda a: selected[a]["tune_PearsonDelta"]), "Saved selection changed")
    original.require(freeze["TUNE"] == {a: selected[a]["tune_PearsonDelta"] for a in original.ARMS} and freeze["hold_truth_opened"] is False, "Invalid TUNE freeze")
    for arm in results.values():
        for row in arm.values():
            original.require(base.sha(Path(row["checkpoint"])) == row["checkpoint_sha256"], "Checkpoint bytes changed")
    data = original.prepare(args, verification=True)
    with np.load(data["scoring"], allow_pickle=False) as scoring:
        truth_hold = np.asarray(scoring["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(scoring["perts_hold"].astype(str), data["perts"]["hold"])
    truths = {"fit": data["truth_fit"], "tune": data["truth_tune"], "hold": truth_hold}
    errors, scores, diagnostics, training_shas = {}, {}, {"early": panel.read_json(args.out / "diagnostics_early.json")}, set()
    early_sha = base.sha(args.out / "diagnostics_early.json")
    for arm in original.ARMS:
        model, folder = original.load_model(args, data, arm, steps[arm])
        metadata = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
        training_shas.add(metadata["github_sha"])
        del metadata
        outputs, _, _ = original.predictions(model, arm, data, args.chunk_size)
        errors[arm] = original.compare_saved(outputs, folder)
        with np.load(folder / "hold.npz", allow_pickle=False) as saved:
            scores[arm] = panel.pearson_rows(saved["gene_delta"], truth_hold)
        selected[arm]["hold_PearsonDelta"] = float(scores[arm].mean())
        if arm == "late":
            diagnostics[arm] = late_diagnostics(model, data, args, truths)
            base.write_json(args.out / "diagnostics_late.json", diagnostics[arm])
        del model
    original.require(base.sha(freeze_path) == freeze_sha, "TUNE freeze bytes changed")
    original.require(len(training_shas) == 1 and next(iter(training_shas)).startswith("dbd5018"), "Original training source identity differs")
    uncertainty = original.paired_uncertainty(scores["early"], scores["late"])
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=data["perts"]["hold"], **scores)
    base.write_json(args.out / "summary.json", {"selection": freeze, "selected_results": selected, "all_checkpoints": results, "early_minus_late_hold_uncertainty": uncertainty, "new_fits": 2, "production_promotion": False, "diagnostics": diagnostics})
    recovery = {"source_sha256": base.sha(Path(__file__)), "original_training_git_sha": next(iter(training_shas)), "closeout_git_sha": os.environ.get("GITHUB_SHA"), "failure": "Late arm incorrectly depends on intervention transmission", "tune_freeze_sha256_unchanged": freeze_sha, "early_diagnostics_reused_sha256": early_sha, "retrained": False, "modified_model_or_original_panel": False}
    base.write_json(args.out / "closeout_provenance.json", recovery)
    files = {**data["hashes"], str(Path(__file__)): base.sha(Path(__file__))}
    outputs = {str(p): base.sha(p) for p in args.out.rglob("*") if p.is_file() and p.name not in ("manifest.json", "runner_verification.json", "cloud_results.ref.json")}
    base.write_json(args.out / "manifest.json", {"files_sha256": files, "outputs_sha256": outputs, "github_sha": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"), "host": platform.node(), "gpu": torch.cuda.get_device_name()})
    base.write_json(args.out / "runner_verification.json", {"verified": True, "models": 2, "max_absolute_errors": errors, "tolerance": TOLERANCE, "github_sha": os.environ.get("GITHUB_SHA"), "host": platform.node(), "numerical_closeout_sha256": base.sha(args.out / "late_numerical_closeout.json")})
    print("INTERVENTION_CLOSEOUT", json.dumps({"selection": freeze, "scores": {a: selected[a]["hold_PearsonDelta"] for a in original.ARMS}, "errors": errors}), flush=True)


if __name__ == "__main__":
    main()
