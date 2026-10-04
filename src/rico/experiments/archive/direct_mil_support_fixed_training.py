"""Train the repaired raw-prior MLP, with frozen FIT-only support masking.

Three fresh eight-epoch fits reproduce the original optimizer and objective.
Original weights and the previous inference-only repair are replay controls.
This is a bug-fix qualification, not a new architecture or model promotion.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_unified_encoder_panel as panel

ARM = "raw_prior_mlp"
EPOCH = 8
ORIGINAL = panel.base.EXP / "unified_encoder_panel/36160635802-1"
INFERENCE_REPAIR = panel.base.EXP / "unified_raw_prior_inference_repair/20260925"
EXPECTED_PANEL_SHA = "68bae69f17c20a008d979201533af5abe314414ff582bab2388a9a60bbf233e3"
EXPECTED_ZERO_COLUMNS = {"raw_gene_family": 2051, "raw_corum": 6}
EXPECTED_WIDTHS = {"raw_gene_family": 8810, "raw_corum": 128}
TOLERANCE = 1e-6


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def self_test():
    """An unseen activation must not reach an untrained random input weight."""
    x = torch.tensor([[1., 0.], [-1., 0.], [1., 1948.929]], dtype=torch.float64)
    unsupported = (x[:2] == 0).all(0)
    fixed = x.clone()
    fixed[:, unsupported] = 0
    weight = torch.tensor([[.3, 7.]], dtype=torch.float64, requires_grad=True)
    original, repaired = F.linear(x, weight), F.linear(fixed, weight)
    require(torch.equal(original[:2], repaired[:2]), "Fixture changed FIT")
    require(torch.equal(repaired[0], repaired[2]), "Unsupported contribution survived")
    repaired[:2].square().sum().backward()
    require(weight.grad[0, 1] == 0, "Unsupported coordinate received task gradient")
    require(torch.isfinite(repaired).all(), "Fixture produced nonfinite values")
    return {"passed": True, "fit_outputs_bit_identical": True,
            "unsupported_task_gradient": float(weight.grad[0, 1]),
            "unseen_original_minus_fixed": float((original[2] - repaired[2]).detach())}


def prepare(args, verification=False):
    require(panel.base.sha(Path(panel.__file__)) == EXPECTED_PANEL_SHA, "Original trainer changed")
    # Qualification concerns these exact cached inputs; path overrides must not
    # bypass the original manifest's path-keyed checksum comparisons.
    for name, canonical in (("original", ORIGINAL), ("cache", panel.CACHE), ("control", panel.CONTROL),
                            ("stack", panel.SOURCE / "stack"), ("inference_repair", INFERENCE_REPAIR)):
        require(getattr(args, name).resolve() == canonical.resolve(), "Noncanonical qualification input: " + name)
    original_manifest = panel.read_json(args.original / "manifest.json")
    expected = original_manifest["files_sha256"]
    args.assets = args.original / "assets/assets.npz"
    original_metadata = args.original / "assets/metadata.json"
    norms = args.original / "assets/normalizers.npz"
    for path in (args.assets, original_metadata):
        require(panel.base.sha(path) == expected[str(path)], "Original asset changed: " + str(path))
    require(panel.base.sha(norms) == original_manifest["preprocessing_sha256"], "Original normalizers changed")
    metadata = panel.read_json(original_metadata)
    metadata["arms"] = {ARM: metadata["arms"][ARM]}
    require(not metadata["arms"][ARM]["relations"], "FIT-target support masking is not qualified for graph paths")
    prefix = "verification_" if verification else ""
    args.asset_metadata = args.out / (prefix + "restricted_metadata.json")
    panel.base.write_json(args.asset_metadata, metadata)
    data = panel.prepare(args, args.out / (prefix + "assets"), normalizer_input=norms)
    # Verify all shared original inputs, including source, teacher and scorer.
    for path, actual in data["hashes"].items():
        if path == str(args.asset_metadata):
            continue  # This run's intentionally restricted, raw-only declaration.
        require(path in expected, "Required input/source absent from original manifest: " + path)
        require(actual == expected[path], "Original input/source changed: " + path)
    require(not data["assets"]["adjacency"], "No graph is allowed in this qualification")
    require(set(data["assets"]["features"]) == set(metadata["arms"][ARM]["modalities"]), "Unexpected loaded feature block")
    data["hashes"][str(norms)] = panel.base.sha(norms)
    data["hashes"][str(Path(__file__))] = panel.base.sha(Path(__file__))
    data["hashes"][str(args.original / "manifest.json")] = panel.base.sha(args.original / "manifest.json")
    return data


def support_mask(args, data, verification=False):
    assets = data["assets"]
    path = args.out / "frozen_support_mask.npz"
    axes = {"genes": assets["genes"],
            "source_asset_sha256": np.asarray(data["hashes"][str(args.assets)]),
            "source_normalizer_sha256": np.asarray(data["hashes"][str(args.original / "assets/normalizers.npz")])}
    for split in panel.SPLITS:
        axes[split + "_indices"] = assets["indices"][split].cpu().numpy()
        axes["perts_" + split] = data["perts"][split]
    for name, values in assets["features"].items():
        axes[name + "_width"] = np.asarray(values.shape[1])
    if verification:
        # Inference consumes the saved artifact; it never rediscovers support.
        with np.load(path, allow_pickle=False) as z:
            for key, expected in axes.items():
                np.testing.assert_array_equal(z[key], expected)
            masks = {name: z[name + "_unsupported"].copy() for name in EXPECTED_ZERO_COLUMNS}
    else:
        masks = {name: (assets["features"][name][assets["indices"]["fit"]] == 0).all(0).cpu().numpy()
                 for name in EXPECTED_ZERO_COLUMNS}
        fixture_mask = args.inference_repair / "frozen_unsupported_column_mask.npz"
        with np.load(fixture_mask, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["genes"].astype(str), axes["genes"])
            np.testing.assert_array_equal(z["fit_indices"], axes["fit_indices"])
            for name, mask in masks.items():
                np.testing.assert_array_equal(mask, z[name + "_unsupported_fit_zero_columns"])
        for filename in ("frozen_unsupported_column_mask.npz", "cloud_results.ref.json", "original_inputs_hashes.json"):
            fixture = args.inference_repair / filename
            data["hashes"][str(fixture)] = panel.base.sha(fixture)
        provenance = panel.read_json(args.inference_repair / "original_inputs_hashes.json")
        for filename, record in provenance.items():
            require(panel.base.sha(Path(filename)) == record["sha256"], "Prior repair source changed: " + filename)
        cloud = panel.read_json(args.inference_repair / "cloud_results.ref.json")
        require(cloud["snapshot"]["revision"] == "fb710eaafc767cb8ea48f512feba58d7db2b39ba365dabb1ac9792ec27108c3f",
                "Prior repair cloud provenance changed")
        np.savez_compressed(path, **axes, **{name + "_unsupported": mask for name, mask in masks.items()})
    originals = dict(assets["features"])
    repaired = dict(originals)
    changes = {}
    for name, mask in masks.items():
        values = originals[name]
        require(values.shape[1] == EXPECTED_WIDTHS[name], "Feature width changed: " + name)
        require(mask.dtype == np.bool_ and mask.shape == (values.shape[1],), "Invalid frozen mask")
        require(int(mask.sum()) == EXPECTED_ZERO_COLUMNS[name], "FIT-zero support count changed: " + name)
        mask_t = torch.as_tensor(mask, device=data["device"])
        fit = values[assets["indices"]["fit"]]
        require(torch.count_nonzero(fit[:, mask_t]) == 0, "Frozen mask removes an active FIT feature")
        repaired[name] = values.clone()
        repaired[name][:, mask_t] = 0
        require(torch.equal(fit, repaired[name][assets["indices"]["fit"]]), "FIT feature matrix changed")
        changes[name] = {"unsupported_columns": int(mask.sum()), "fit_feature_max_abs_change": 0.,
                         **{s + "_affected_rows": int((values[assets["indices"][s]][:, mask_t] != 0).any(1).sum())
                            for s in panel.SPLITS}}
    data["hashes"][str(path)] = panel.base.sha(path)
    assets["features"] = repaired
    return originals, repaired, changes


@torch.no_grad()
def fit_outputs(model, data):
    model.eval()
    query, identity, fit_identity = panel.representations(model, ARM, data, "fit")
    indices = torch.arange(len(data["memory"]), device=data["device"])
    coefficients = F.softmax(panel.retrieval_logits(query, identity, fit_identity, data["keys"], self_idx=indices), 1) @ data["memory"]
    return {"query": query, "identity_z": identity, "self_excluded_coefficients": coefficients}


def prediction_errors(actual, path, fields=panel.PREDICTION_FIELDS):
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(actual["perts"], saved["perts"].astype(str))
        return {key: float(np.max(np.abs(actual[key] - saved[key]))) for key in fields}


def replay_controls(args, data, originals, repaired):
    results, diagnostics = {"original@8": {}, "inference_repaired@8": {}}, {}
    for seed in panel.SEEDS:
        source = args.original / "runs" / ARM / str(seed) / str(EPOCH)
        original_row = panel.read_json(source / "result.json")
        cp = source / "model.pt"
        require(panel.base.sha(cp) == original_row["checkpoint_sha256"], "Original checkpoint changed")
        data["hashes"][str(cp)] = panel.base.sha(cp)
        model = panel.initialize(ARM, seed, data)
        model.load_state_dict(torch.load(cp, map_location=data["device"], weights_only=False)["state_dict"], strict=True)
        data["assets"]["features"] = originals
        before = fit_outputs(model, data)
        data["assets"]["features"] = repaired
        after = fit_outputs(model, data)
        parity = {k: float((before[k] - after[k]).abs().max()) for k in before}
        require(max(parity.values()) == 0, "Support mask changed cached FIT predictions")
        errors = {}
        for variant, features in (("original", originals), ("inference_repaired", repaired)):
            data["assets"]["features"] = features
            destination = args.out / "controls" / variant
            row = panel.save_checkpoint(model, ARM, seed, EPOCH, data, destination, source_checkpoint=cp)
            results[variant + "@8"][str(seed)] = row
            for split in ("tune", "hold"):
                reference = source / (split + ".npz") if variant == "original" else args.inference_repair / str(EPOCH) / str(seed) / (split + ".npz")
                data["hashes"][str(reference)] = panel.base.sha(reference)
                actual = panel.predict(model, ARM, data, split)
                fields = panel.PREDICTION_FIELDS if variant == "original" else ("coefficients", "gene_delta")
                errors[variant + "/" + split] = prediction_errors(actual, reference, fields)
                require(max(errors[variant + "/" + split].values()) <= TOLERANCE, "Cached prediction replay failed")
                if variant == "inference_repaired":
                    require(errors[variant + "/" + split]["coefficients"] == 0, "Prior repair coefficient replay is not exact")
        diagnostics[str(seed)] = {"fit_mask_parity": parity, "prediction_replay_errors": errors}
        del model
    data["assets"]["features"] = repaired
    return results, diagnostics


def training_parity(args, data, rows):
    """Report drift instead of assuming masking reproduces optimizer execution."""
    report = {}
    for seed in panel.SEEDS:
        source = args.original / "runs" / ARM / str(seed) / str(EPOCH) / "model.pt"
        trained = Path(rows[str(seed)]["checkpoint"])
        old = torch.load(source, map_location="cpu", weights_only=False)
        new = torch.load(trained, map_location="cpu", weights_only=False)
        require(old["state_dict"].keys() == new["state_dict"].keys(), "Model parameter schema changed")
        state_errors = {k: float((v - new["state_dict"][k]).abs().max()) for k, v in old["state_dict"].items()}
        history_errors = {key: max(abs(a[key] - b[key]) for a, b in zip(old["history"], new["history"]))
                          for key in ("loss", "coefficient_MSE", "coefficient_corr_loss", "identity_loss")}
        require(len(old["history"]) == len(new["history"]) == EPOCH, "Training schedule changed")
        model = panel.initialize(ARM, seed, data)
        model.load_state_dict(new["state_dict"], strict=True)
        errors = {s: prediction_errors(panel.predict(model, ARM, data, s),
                  args.out / "controls/inference_repaired/runs" / ARM / str(seed) / str(EPOCH) / (s + ".npz"))
                  for s in ("tune", "hold")}
        maximum = max(*state_errors.values(), *history_errors.values(), *(v for e in errors.values() for v in e.values()))
        report[str(seed)] = {"state_max_absolute_error": max(state_errors.values()),
                             "state_errors": state_errors, "training_history_errors": history_errors,
                             "prediction_errors_vs_masked_original": errors, "within_1e_6": maximum <= TOLERANCE}
        del old, new, model
    return report


def average(results, metric):
    return {name: {"mean": float(np.mean([r[metric] for r in rows.values()])),
                   "sample_sd": float(np.std([r[metric] for r in rows.values()], ddof=1))}
            for name, rows in results.items()}


def verify(args):
    manifest = panel.read_json(args.out / "manifest.json")
    for path, expected in manifest["files_sha256"].items():
        require(panel.base.sha(Path(path)) == expected, "Frozen input/output changed: " + path)
    data = prepare(args, verification=True)
    support_mask(args, data, verification=True)
    summary = panel.read_json(args.out / "summary.json")
    errors = {}
    for seed in panel.SEEDS:
        row = summary["results"]["trained_repaired@8"][str(seed)]
        checkpoint = Path(row["checkpoint"])
        require(panel.base.sha(checkpoint) == row["checkpoint_sha256"], "Trained checkpoint changed")
        model = panel.initialize(ARM, seed, data)
        model.load_state_dict(torch.load(checkpoint, map_location=data["device"], weights_only=False)["state_dict"], strict=True)
        for split in ("tune", "hold"):
            errors[str(seed) + "/" + split] = prediction_errors(panel.predict(model, ARM, data, split), checkpoint.parent / (split + ".npz"))
            require(max(errors[str(seed) + "/" + split].values()) <= TOLERANCE, "Fresh-process trained replay failed")
        del model
    verified = {"verified": True, "host": platform.node(), "checkpoints": len(panel.SEEDS),
                "frozen_support_mask_sha256": panel.base.sha(args.out / "frozen_support_mask.npz"),
                "max_absolute_errors": errors, "support_rediscovered": False,
                "training_parity_within_1e_6": summary["training_parity_within_1e_6"]}
    panel.base.write_json(args.out / "runner_verification.json", verified)
    print("SUPPORT_FIXED_VERIFIED", json.dumps(verified), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--original", type=Path, default=ORIGINAL)
    p.add_argument("--inference-repair", type=Path, default=INFERENCE_REPAIR)
    p.add_argument("--cache", type=Path, default=panel.CACHE)
    p.add_argument("--control", type=Path, default=panel.CONTROL)
    p.add_argument("--stack", type=Path, default=panel.SOURCE / "stack")
    p.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run only the small CPU numerical fixture")
    args = p.parse_args()
    if args.self_test:
        print("SUPPORT_FIXED_SELF_TEST", json.dumps(self_test()), flush=True)
        return
    require(args.out is not None, "--out is required for training or verification")
    # The imported original file stays immutable; only this process's schedule changes.
    panel.CHECKPOINT_EPOCHS = (EPOCH,)
    if args.verify:
        verify(args)
        return
    require(not (args.out / "predeclared_policy.json").exists(), "A fresh run directory is required")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = {"comparison": "Original cached raw-prior MLP, inference repair, and support-fixed fresh training",
              "arm": ARM, "seeds": list(panel.SEEDS), "epochs": [EPOCH], "new_fits": 3,
              "selection": "Epoch8 fixed from prior TUNE selection; no reselection or hyperparameter tuning",
              "mask": "Normalized FIT-all-zero gene_family/CORUM columns only, frozen and applied to every split",
              "optimizer": "Unmodified original panel.train AdamW, learning rate, weight decay, batch order, objective",
              "expected_training_effect": "None: FIT inputs unchanged; compare actual parameters, losses and predictions",
              "hold_truth_opened": False, "production_promotion": False,
              "best_legacy_mean_HOLD_reference": .5747010007434407,
              "scope": "Previously observed development HOLD; no independent test claim; no graph support-mask claim"}
    panel.base.write_json(args.out / "predeclared_policy.json", policy)
    panel.base.write_json(args.out / "numerical_self_test.json", self_test())
    data = prepare(args)
    originals, repaired, changes = support_mask(args, data)
    panel.base.write_json(args.out / "support_mask_audit.json", changes)
    results, replay = replay_controls(args, data, originals, repaired)
    panel.base.write_json(args.out / "pretraining_replay.json", replay)
    results["trained_repaired@8"] = {str(seed): panel.train(ARM, seed, data, args.out)[EPOCH] for seed in panel.SEEDS}
    parity = training_parity(args, data, results["trained_repaired@8"])
    tune = average(results, "tune_PearsonDelta")
    freeze = {"epoch": EPOCH, "selection": "Predeclared fixed epoch; all three seeds retained", "aggregate_tune": tune,
              "hold_truth_opened": False, "production_promotion": False}
    panel.base.write_json(args.out / "tune_freeze.json", freeze)
    # All fits and the TUNE report are frozen before opening the HOLD labels.
    with np.load(data["scoring"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str), data["perts"]["hold"])
        truth = np.asarray(z["global_delta_hold"], np.float32)
    scores = {}
    for name, rows in results.items():
        values = []
        for row in rows.values():
            folder = Path(row["checkpoint"]).parent
            with np.load(folder / "hold.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["perts"].astype(str), data["perts"]["hold"])
                values.append(panel.pearson_rows(z["gene_delta"], truth))
                row["hold_PearsonDelta"] = float(values[-1].mean())
            panel.base.write_json(folder / "result.json", row)
        scores[name] = np.stack(values)
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=data["perts"]["hold"], seeds=np.asarray(panel.SEEDS), **scores)
    summary = {"results": results, "aggregate_tune": tune, "aggregate_hold": average(results, "hold_PearsonDelta"),
               "paired_hold_uncertainty": {name: panel.paired_uncertainty(scores["trained_repaired@8"], scores[name])
                                           for name in ("original@8", "inference_repaired@8")},
               "training_parity": parity, "training_parity_within_1e_6": all(r["within_1e_6"] for r in parity.values()),
               "support_mask": changes, "new_fits": 3, "production_promotion": False,
               "best_legacy_mean_HOLD_reference": policy["best_legacy_mean_HOLD_reference"],
               "caveat": policy["scope"]}
    panel.base.write_json(args.out / "summary.json", summary)
    for path in args.out.rglob("*"):
        # Workflow tee logs continue changing after this function prints its result.
        if path.is_file() and path.suffix != ".log":
            data["hashes"][str(path)] = panel.base.sha(path)
    panel.base.write_json(args.out / "manifest.json", {"files_sha256": data["hashes"], "github_sha": os.environ.get("GITHUB_SHA"),
                          "run_id": os.environ.get("GITHUB_RUN_ID"), "host": platform.node(), "gpu": torch.cuda.get_device_name(),
                          "policy_sha256": panel.base.sha(args.out / "predeclared_policy.json")})
    print("SUPPORT_FIXED_FINAL", json.dumps({k: summary[k] for k in ("aggregate_tune", "aggregate_hold", "training_parity_within_1e_6", "paired_hold_uncertainty")}), flush=True)


if __name__ == "__main__":
    main()
