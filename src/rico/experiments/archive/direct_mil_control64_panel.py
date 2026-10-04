"""Matched Control64 addition to aligned_legacy@16; three new student fits.

The added input is the frozen predicted 64-cluster probability vector on every
split. It is not an observed control, a cross-fitted feature, or new information
conditional on Family64. The existing Family64 input and retrieval term remain.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_unified_encoder_panel as panel

base = panel.base
SEEDS = panel.SEEDS
SPLITS = panel.SPLITS
EPOCHS = 16
ARMS = ("baseline", "control64")
ORIGINAL = base.EXP / "unified_encoder_panel/36160635802-1"
EXPECTED_PANEL_SHA = "68bae69f17c20a008d979201533af5abe314414ff582bab2388a9a60bbf233e3"
# Exact hashes recorded by the original panel, run 36160635802-1. Roles are
# required independently of machine paths; absent/ambiguous membership fails.
PINNED_ROLES = {
    "freeze": ("frozen_direct_mil_1500_clean_2026-09-25.json", "b12fbcd419543a4a8aec0e953f1485742cf15a08a2876d67672b9ed446d08e91"),
    "panel_source": ("direct_mil_unified_encoder_panel.py", EXPECTED_PANEL_SHA),
    "base_source": ("direct_mil_1500_clean_recovery.py", "2f3008ae143323b004b9a47d9514a373dc14d004b17332557712fa43893d38f6"),
    "domain_source": ("direct_mil.py", "4a8c139d668934e7f900dbfd4c6d4c2b57c1cbb39da115daa3c1b0020fe97799"),
    "metrics_source": ("metrics.py", "ee71f4815eb353af88e587faba6c5b1a1f801bbe1407eb3648ae61c02ed8cc01"),
    "shift_source": ("clean_mil_behavior_distill.py", "042ec9a534b0c28fb9c1098414e88278ed1dd451cc3db6b2431926d2c6fedc8f"),
    "uncertainty_source": ("direct_mil_seed_identity_panel.py", "5814a8a248bc0abb8591751cf01988133cafdfd55bb42be4fdd264edf2613604"),
    "family": ("family64.npz", "121e48b76ca786b906c94988ad9df47a2ea0655519f96b168eb736d1dbf91c30"),
    "response": ("response_target_bundle.npz", "ca774eef180eeb5f906d454adfa09a3a3b37a19b4b569dc95c8bfcdb64845a7c"),
    "control": ("ctrl19_holdout.npz", "08207159fa838d793d05702b3578446fa018c4f950bb45f2bca1bd45edbd887f"),
    "features": ("features.npz", "1968047921d09301cd68898d4e5793c8ca133354ac24a771718712289a0bfe69"),
    "teacher": ("teacher_keys.npy", "e3e36cb29c2544cf00d732bdd22c666cbc2c4736cb01d710972948a799ebedac"),
    "loader": ("loader_diagnostics.json", "d8f3ca1c07c3667686b5f8bf8b3d3f0e2812389631061e26ba410d163442659e"),
    "scoring": ("global_control_scoring_truth.npz", "cab3e8d540bd9f7f17d32047de896fa4ebe00387efae98277b468995f41cad66"),
}
PINNED_BASELINES = {
    123460: "3a64a2580ed159a0297767a509cf985fa16bfc54c81d4feeda42cbf8e2afb8e1",
    123461: "f38154b528d9e53267a4099b6c3795849e8dfe2ea543bd8a6c0852d56d664b2c",
    123462: "e0a5d2bcfa0586cc9dd4986cfba2ce4045935b4680075312b0599d4cf7f92ea1",
}


def initialize(arm, seed, device):
    """Preserve every original parameter and RNG; added columns start at zero."""
    base.seed_all(seed + 23)
    model = panel.DirectMILStudent(176)
    if arm == "control64":
        old = model.body[0]
        with torch.random.fork_rng(devices=[]):
            expanded = nn.Linear(240, old.out_features)
        with torch.no_grad():
            expanded.weight[:, :176].copy_(old.weight)
            expanded.weight[:, 176:].zero_()
            expanded.bias.copy_(old.bias)
        model.body[0] = expanded
    elif arm != "baseline":
        raise ValueError(arm)
    return model.to(device)


def check_probabilities(value, n, split):
    if value.shape != (n, 64) or not np.isfinite(value).all():
        raise ValueError("Invalid Control64 dimensions/values: " + split)
    if value.min() < 0 or value.max() > 1:
        raise ValueError("Control64 is not a probability vector: " + split)
    np.testing.assert_allclose(value.sum(1), 1., rtol=0, atol=1e-5)


def prepare(args):
    """Load only frozen legacy inputs; no AG vectors or graph construction."""
    if not torch.cuda.is_available():
        raise RuntimeError("Use the dedicated L4 CUDA runner")
    if base.sha(Path(panel.__file__)) != EXPECTED_PANEL_SHA:
        raise RuntimeError("Pinned original panel implementation changed")
    device = torch.device("cuda")
    base.seed_all(SEEDS[0])
    frozen = panel.read_json(args.freeze)
    diagnostics = panel.read_json(args.cache / "loader_diagnostics.json")
    original_manifest = panel.read_json(args.original / "manifest.json")
    scoring = base.BASE_ROOT / "global_control_scoring_truth.npz"
    role_paths = {"freeze": args.freeze, "panel_source": Path(panel.__file__), "base_source": Path(base.__file__),
                  "domain_source": Path(panel.domain_module.__file__), "metrics_source": Path(panel.metrics_module.__file__),
                  "shift_source": Path(panel.shift_module.__file__), "uncertainty_source": Path(panel.seed_panel_module.__file__),
                  "family": args.stack / "family64.npz", "response": args.stack / "response_target_bundle.npz",
                  "control": args.stack / "ctrl19_holdout.npz", "features": args.cache / "features.npz",
                  "teacher": args.cache / "teacher_keys.npy", "loader": args.cache / "loader_diagnostics.json", "scoring": scoring}
    if set(role_paths) != set(PINNED_ROLES):
        raise RuntimeError("Required provenance roles changed")
    hashes = {str(p): base.sha(p) for p in [*role_paths.values(), args.original / "manifest.json", Path(__file__)]}
    provenance = {}
    for role, path in role_paths.items():
        basename, expected = PINNED_ROLES[role]
        members = [(p, digest) for p, digest in original_manifest["files_sha256"].items() if Path(p).name == basename]
        if len(members) != 1 or members[0][1] != expected:
            raise RuntimeError("Original manifest missing, ambiguous, or changed role: " + role)
        if path.name != basename or hashes[str(path)] != expected:
            raise RuntimeError("Pinned source/input differs for role: " + role)
        provenance[role] = {"path": str(path), "original_path": members[0][0], "sha256": expected}
    for name, key in (("family64.npz", "family64_sha256"),
                      ("response_target_bundle.npz", "response_bundle_sha256"),
                      ("ctrl19_holdout.npz", "ctrl19_sha256")):
        if hashes[str(args.stack / name)] != frozen["stack"][key]:
            raise RuntimeError("Frozen stack mismatch: " + name)
    with np.load(args.cache / "features.npz", allow_pickle=False) as z:
        legacy = {s: np.asarray(z[f"input_{s}"], np.float32) for s in SPLITS}
        perts = {s: z[f"perts_{s}"].astype(str) for s in SPLITS}
    if len(set(np.concatenate(list(perts.values())))) != sum(map(len, perts.values())):
        raise ValueError("Perturbation identifiers overlap or repeat")
    for s in SPLITS:
        if legacy[s].shape != (len(perts[s]), 176) or not np.isfinite(legacy[s]).all():
            raise ValueError("Invalid legacy student features: " + s)
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as z:
        coeff = np.asarray(z["coefficient_targets_fit"], np.float32)
        decoder = np.asarray(z["response_decoder"], np.float32)
        shift_fit = np.asarray(z["gene_shift_fit"], np.float32)
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
    penalty = float(diagnostics["shift_selection"]["selected"]["penalty"])
    probabilities, shifts = {}, {}
    with np.load(args.stack / "ctrl19_holdout.npz", allow_pickle=False) as z:
        # Observed FIT control appears only in the already-frozen shift model.
        ctrl_fit = np.asarray(z["ctrl19_fit"], np.float32)
        ctrl_decoder = np.asarray(z["cluster_decoder"], np.float32)
        for s in SPLITS:
            np.testing.assert_array_equal(z[f"perts_{s}"].astype(str), perts[s])
            probabilities[s] = np.asarray(z[f"cluster_probability_{s}"], np.float32)
            check_probabilities(probabilities[s], len(perts[s]), s)
        for s in ("tune", "hold"):
            shifts[s] = panel._ridge_predict(ctrl_fit, shift_fit, probabilities[s] @ ctrl_decoder, penalty)
    with np.load(args.stack / "family64.npz", allow_pickle=False) as z:
        hgnc = {s: z["hgnc_ids_" + ("hold_proxy" if s == "hold" else s)].astype(str) for s in SPLITS}
    # NPZ members are loaded lazily: no HOLD labels before tune_freeze.json.
    with np.load(scoring, allow_pickle=False) as z:
        truth_tune = np.asarray(z["global_delta_tune"], np.float32)
        np.testing.assert_array_equal(z["perts_tune"].astype(str), perts["tune"])
    keys = np.asarray(np.load(args.cache / "teacher_keys.npy", allow_pickle=False), np.float32)
    if keys.shape != (len(perts["fit"]), 128) or coeff.shape != (len(perts["fit"]), 210):
        raise ValueError("Frozen teacher/memory shape changed")
    if not all(np.isfinite(x).all() for x in (keys, coeff, decoder, truth_tune, *shifts.values())):
        raise ValueError("Nonfinite frozen arrays")
    common = {"device": device, "perts": perts, "hgnc_ids": hgnc, "hashes": hashes,
              "keys": F.normalize(torch.as_tensor(keys, device=device), dim=1),
              "memory": torch.as_tensor(coeff, device=device), "decoder": decoder,
              "shifts": shifts, "truth_tune": truth_tune, "scoring": scoring,
              "shift_penalty": penalty, "provenance_roles": provenance, "assets": {"arms": {}}}
    data = {}
    for arm in ARMS:
        arrays = legacy if arm == "baseline" else {s: np.concatenate((legacy[s], probabilities[s]), 1) for s in SPLITS}
        data[arm] = {**common, "legacy": {s: torch.as_tensor(arrays[s], device=device) for s in SPLITS}}
    audit = {}
    for s, value in probabilities.items():
        audit[s] = {"shape": list(value.shape), "minimum": float(value.min()), "maximum": float(value.max()),
                    "row_sum_max_error": float(np.max(np.abs(value.sum(1) - 1))),
                    "row_l2_norm_quantiles": np.quantile(np.linalg.norm(value, axis=1), [0, .5, 1]).tolist(),
                    "coordinate_std_quantiles": np.quantile(value.std(0), [0, .5, 1]).tolist(),
                    "mean_entropy": float(-(value * np.log(np.maximum(value, 1e-30))).sum(1).mean()),
                    "legacy_row_l2_norm_mean": float(np.linalg.norm(legacy[s], axis=1).mean())}
    return data, probabilities, audit


def initialization_check(seed, data):
    old = initialize("baseline", seed, data["baseline"]["device"])
    rng = torch.get_rng_state().clone()
    new = initialize("control64", seed, data["control64"]["device"])
    if not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError("Expansion changed CPU RNG")
    for key, value in old.state_dict().items():
        actual = new.state_dict()[key]
        if key == "body.0.weight":
            actual = actual[:, :176]
        if not torch.equal(value, actual):
            raise AssertionError("Original initialization changed: " + key)
    errors = {}
    with torch.no_grad():
        for s in SPLITS:
            q0 = old(data["baseline"]["legacy"][s])
            q1 = new(data["control64"]["legacy"][s])
            error = float((q0 - q1).abs().max().cpu())
            if error > 1e-6:
                raise AssertionError((s, error))
            errors[s] = error
    return {"copied_parameters_bit_identical": True, "extra_weights_zero": True,
            "rng_preserved": True, "initial_query_max_absolute_errors": errors}


def training_loss(model, data, idx):
    query, z, z_fit = panel.representations(model, "aligned_legacy", data, "fit", idx)
    logits = panel.retrieval_logits(query, z, z_fit, data["keys"], self_idx=idx)
    prediction = F.softmax(logits, 1) @ data["memory"]
    mse = F.mse_loss(prediction, data["memory"][idx])
    corr = 1 - base.rowcorr_t(prediction, data["memory"][idx]).mean()
    identity = 1 - F.cosine_similarity(query, data["keys"][idx], dim=1).mean()
    return mse + .20 * corr + identity, mse, corr, identity


def train(seed, data):
    model = initialize("control64", seed, data["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    generator = torch.Generator(device=data["device"]).manual_seed(seed + 29)
    history, gradient_max, start_time = [], 0., time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(data["memory"]), generator=generator, device=data["device"])
        losses = []
        for start in range(0, len(order), base.BATCH):
            idx = order[start:start + base.BATCH]
            terms = training_loss(model, data, idx)
            if not torch.isfinite(terms[0]):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            terms[0].backward()
            if start == 0:
                gradient_max = max(gradient_max, float(model.body[0].weight.grad[:, 176:].norm().cpu()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP, error_if_nonfinite=True)
            optimizer.step()
            losses.append([float(t.detach().cpu()) for t in terms])
        means = np.mean(losses, 0)
        history.append(dict(zip(("loss", "coefficient_MSE", "coefficient_corr_loss", "identity_loss"), means.tolist()),
                            epoch=epoch, elapsed_seconds=time.monotonic() - start_time))
        print("CONTROL64_EPOCH", json.dumps({"seed": seed, **history[-1]}), flush=True)
    if gradient_max <= 0 or not np.isfinite(gradient_max):
        raise RuntimeError("Control64 branch did not receive a finite task gradient")
    history[-1]["control_weight_gradient_norm_max"] = gradient_max
    history[-1]["control_weight_norm"] = float(model.body[0].weight[:, 176:].detach().norm().cpu())
    history[-1]["parameter_count"] = sum(p.numel() for p in model.parameters())
    return model, history


def save(model, arm, seed, data, args, history=None, source=None):
    folder = args.out / "runs" / arm / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "model.pt"
    if source is None:
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "arm": arm, "seed": seed, "epoch": EPOCHS, "history": history}, checkpoint)
    else:
        shutil.copyfile(source, checkpoint)
    row = {"arm": arm, "seed": seed, "epoch": EPOCHS, "checkpoint": str(checkpoint),
           "checkpoint_sha256": base.sha(checkpoint), "reused_checkpoint": source is not None,
           "training": history[-1] if history else None,
           "collapse": panel.collapse_statistics(model, "aligned_legacy", data, folder / "fit_identity.npz")}
    for split in ("tune", "hold"):
        prediction = panel.predict(model, "aligned_legacy", data, split)
        if source is not None:
            reference = source.parent / (split + ".npz")
            data["hashes"][str(reference)] = base.sha(reference)
            with np.load(reference, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["perts"].astype(str), prediction["perts"])
                errors = {k: float(np.max(np.abs(prediction[k] - z[k]))) for k in panel.PREDICTION_FIELDS}
            if max(errors.values()) > 1e-6:
                raise RuntimeError("Cached baseline replay differs: " + str(errors))
            row[split + "_cached_replay_errors"] = errors
        np.savez_compressed(folder / (split + ".npz"), **prediction)
        if split == "tune":
            row["tune_PearsonDelta"] = float(panel.pearson_delta(prediction["gene_delta"], data["truth_tune"]))
    base.write_json(folder / "result.json", row)
    return row


def verify(args):
    manifest = panel.read_json(args.out / "manifest.json")
    for path, expected in {**manifest["files_sha256"], **manifest["outputs_sha256"]}.items():
        if base.sha(Path(path)) != expected:
            raise RuntimeError("Input/source/output changed: " + path)
    data, _, _ = prepare(args)
    errors = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = args.out / "runs" / arm / str(seed)
            model = initialize(arm, seed, data[arm]["device"])
            model.load_state_dict(torch.load(folder / "model.pt", map_location=data[arm]["device"], weights_only=False)["state_dict"], strict=True)
            for split in ("tune", "hold"):
                actual = panel.predict(model, "aligned_legacy", data[arm], split)
                with np.load(folder / (split + ".npz"), allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["perts"].astype(str), actual["perts"])
                    for field in panel.PREDICTION_FIELDS:
                        error = float(np.max(np.abs(actual[field] - z[field])))
                        if error > 1e-6:
                            raise RuntimeError(f"Fresh-process replay mismatch: {arm}/{seed}/{split}/{field}: {error}")
                        errors[f"{arm}/{seed}/{split}/{field}"] = error
    receipt = {"verified": True, "models": 6, "prediction_tolerance": 1e-6,
               "max_absolute_errors": errors, "host": platform.node(), "github_sha": os.environ.get("GITHUB_SHA")}
    base.write_json(args.out / "runner_verification.json", receipt)
    print("CONTROL64_VERIFIED", json.dumps(receipt), flush=True)


def self_test():
    device = torch.device("cpu")
    torch.manual_seed(91)
    x, probability = torch.randn(11, 176), torch.softmax(torch.randn(11, 64), 1)
    data = {"baseline": {"device": device, "legacy": {s: x for s in SPLITS}},
            "control64": {"device": device, "legacy": {s: torch.cat((x, probability), 1) for s in SPLITS}}}
    result = initialization_check(SEEDS[0], data)
    check_probabilities(probability.numpy(), len(x), "fixture")
    model = initialize("control64", SEEDS[0], device)
    target = F.normalize(torch.randn(11, 128), dim=1)
    loss = 1 - F.cosine_similarity(model(data["control64"]["legacy"]["fit"]), target, dim=1).mean()
    loss.backward()
    gradient = float(model.body[0].weight.grad[:, 176:].norm())
    if not np.isfinite(gradient) or gradient <= 0:
        raise AssertionError("Zero-initialized Control64 columns are disconnected")
    result.update(passed=True, control_column_gradient_norm=gradient)
    print("CONTROL64_SELF_TEST", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--cache", type=Path, default=panel.CACHE)
    parser.add_argument("--stack", type=Path, default=panel.SOURCE / "stack")
    parser.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.out is None:
        parser.error("--out is required")
    if args.verify:
        verify(args); return
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError("Fresh output directory required")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = {"arms": list(ARMS), "seeds": list(SEEDS), "epochs": EPOCHS, "new_fits": 3,
              "comparator": "Saved aligned_legacy@16, freshly replayed for every seed",
              "control_input": "Raw frozen cluster_probability_* on every split; no scaling or observed student control inputs",
              "regime": "FIT predictions are in-sample; upstream Family64 is response-supervised; no cross-fitting in this engineering ablation",
              "remaining_family64_dependencies": ["First 64 legacy student inputs", "Auxiliary identity cosine", "Control64 predictor"],
              "initialization": "All original parameters copied exactly; 64 extra first-layer columns zero; RNG preserved",
              "fixed": "Teacher, 1427 donor memory, decoder, additive shift, family weight 4, temperature .2, optimizer and minibatch seeds",
              "selection": "Fixed epoch16; eligible if mean TUNE gain>0 and >=2/3 paired TUNE seed wins; otherwise baseline; canonical seed123460",
              "production_promotion": False, "hold_truth_opened": False}
    base.write_json(args.out / "predeclared_policy.json", policy)
    base.write_json(args.out / "self_test.json", self_test())
    data, probabilities, audit = prepare(args)
    base.write_json(args.out / "control64_input_audit.json", audit)
    np.savez_compressed(args.out / "control64_inputs.npz", **{f"probability_{s}": v for s, v in probabilities.items()},
                        **{f"perts_{s}": p for s, p in data["baseline"]["perts"].items()})
    checks = {str(seed): initialization_check(seed, data) for seed in SEEDS}
    base.write_json(args.out / "initialization_checks.json", checks)
    results = {a: {} for a in ARMS}
    for seed in SEEDS:
        source = args.original / "runs/aligned_legacy" / str(seed) / "16/model.pt"
        expected = PINNED_BASELINES[seed]
        if base.sha(source) != expected:
            raise RuntimeError("Comparator checkpoint changed")
        data["baseline"]["hashes"][str(source)] = expected
        model = initialize("baseline", seed, data["baseline"]["device"])
        model.load_state_dict(torch.load(source, map_location=data["baseline"]["device"], weights_only=False)["state_dict"], strict=True)
        results["baseline"][str(seed)] = save(model, "baseline", seed, data["baseline"], args, source=source)
        del model
    for seed in SEEDS:
        model, history = train(seed, data["control64"])
        results["control64"][str(seed)] = save(model, "control64", seed, data["control64"], args, history=history)
        del model
    gains = [results["control64"][str(s)]["tune_PearsonDelta"] - results["baseline"][str(s)]["tune_PearsonDelta"] for s in SEEDS]
    eligible = np.mean(gains) > 0 and sum(g > 0 for g in gains) >= 2
    freeze = {"selected_arm": "control64" if eligible else "baseline", "control64_eligible": bool(eligible),
              "mean_tune_gain": float(np.mean(gains)), "tune_seed_wins": sum(g > 0 for g in gains),
              "epoch": EPOCHS, "canonical_seed": SEEDS[0], "hold_truth_opened": False, "production_promotion": False}
    base.write_json(args.out / "tune_freeze.json", freeze)
    # Only now reveal the previously observed development HOLD labels.
    with np.load(data["baseline"]["scoring"], allow_pickle=False) as z:
        truth = np.asarray(z["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(z["perts_hold"].astype(str), data["baseline"]["perts"]["hold"])
    row_scores, aggregate = {}, {}
    for arm in ARMS:
        scores = []
        for seed in SEEDS:
            row = results[arm][str(seed)]
            folder = Path(row["checkpoint"]).parent
            with np.load(folder / "hold.npz", allow_pickle=False) as z:
                scores.append(panel.pearson_rows(z["gene_delta"], truth))
            row["hold_PearsonDelta"] = float(scores[-1].mean())
            base.write_json(folder / "result.json", row)
        row_scores[arm] = np.stack(scores)
        aggregate[arm] = {split: {"mean": float(np.mean([r[split + "_PearsonDelta"] for r in results[arm].values()])),
                                   "sample_sd": float(np.std([r[split + "_PearsonDelta"] for r in results[arm].values()], ddof=1))}
                          for split in ("tune", "hold")}
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=data["baseline"]["perts"]["hold"], seeds=np.asarray(SEEDS), **row_scores)
    summary = {"selection": freeze, "results": results, "aggregate": aggregate,
               "paired_hold_uncertainty": panel.paired_uncertainty(row_scores["control64"], row_scores["baseline"]),
               "new_fits": 3, "caveat": policy["regime"], "production_promotion": False}
    base.write_json(args.out / "summary.json", summary)
    selected_row = results[freeze["selected_arm"]][str(SEEDS[0])]
    base.write_json(args.out / "selected.json", {**freeze, **selected_row, "status": "EXPERIMENT_ONLY"})
    outputs = {str(p): base.sha(p) for p in args.out.rglob("*") if p.is_file()}
    base.write_json(args.out / "manifest.json", {"files_sha256": data["baseline"]["hashes"], "outputs_sha256": outputs,
                    "provenance_roles": data["baseline"]["provenance_roles"],
                    "github_sha": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
                    "host": platform.node(), "gpu": torch.cuda.get_device_name()})
    print("CONTROL64_FINAL", json.dumps({"selection": freeze, "aggregate": aggregate,
          "paired_hold_uncertainty": summary["paired_hold_uncertainty"]}), flush=True)


if __name__ == "__main__":
    main()
