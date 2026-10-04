"""Two isolated context repairs, then one explicitly dispatched full-AG comparison."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from rico.experiments.archive import direct_mil_sparse_hetero_panel as frozen
from rico.experiments.archive import direct_mil_context_repair_model as repair

base, panel = frozen.base, frozen.panel
SEEDS, SPLITS, EPOCHS = frozen.SEEDS, frozen.SPLITS, frozen.EPOCHS
PRIOR = base.EXP / "sparse_hetero_panel/36174478400-1"
PRIOR_MANIFEST_SHA = "9adc83ffbe8a43fba540494addc444959f019c6d62c8fd6cca34458e9f09bc3c"
PRIOR_FREEZE_SHA = "0ceaff79cec2fd20504b20c07507b62f3eb23bd222cff8095901b32d490f14c4"
FROZEN_PANEL_SHA = "5821c20cec7d87406af98eb747b5004a611102fb4bbc56be105eaae74a000f46"
REPAIRS = {
    "frozen_alignment": {"base_arm": "sparse_adapert", "node_initializer": "raw",
                         "sampler_noise_enabled": True, "freeze_delta_projection": True},
    "deterministic_sparse": {"base_arm": "sparse", "node_initializer": "raw",
                             "sampler_noise_enabled": False, "freeze_delta_projection": False},
}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def check_file(path, expected, hashes):
    path = Path(path)
    actual = base.sha(path)
    require(actual == expected, "Pinned file changed: " + str(path))
    hashes[str(path)] = actual


def checked_run(path, expected, hashes):
    check_file(path / "manifest.json", expected, hashes)
    manifest = panel.read_json(path / "manifest.json")
    for name, digest in {**manifest["files_sha256"], **manifest["outputs_sha256"]}.items():
        check_file(Path(name), digest, hashes)
    return manifest


def full_ag(args, raw, verification=False):
    """Normalize once on GPU using FIT rows; fresh replay consumes saved values."""
    data = dict(raw)
    data["blocks"], data["masks"] = {}, {}
    normalizers, audit = {}, {}
    cached = {}
    if verification:
        with np.load(args.out / "ag_normalizers.npz", allow_pickle=False) as z:
            cached = {k: z[k].copy() for k in z.files}
    with np.load(args.assets, allow_pickle=False) as z:
        for name, width in repair.AG_BLOCK_DIMS.items():
            value = torch.as_tensor(np.asarray(z[name], np.float32), device=raw["device"])
            mask = torch.as_tensor(np.asarray(z[name + "_mask"], bool), device=raw["device"])
            require(value.shape == (raw["n_nodes"], width) and mask.shape == (raw["n_nodes"],), "Full AG axes changed")
            require(torch.isfinite(value[mask]).all(), "Nonfinite observed AG values")
            rows = raw["indices"]["fit"]
            observed = rows[mask[rows]]
            require(len(observed) >= 2, "Insufficient observed FIT AG nodes")
            if verification:
                center = torch.as_tensor(cached[name + "_center"], device=raw["device"])
                scale = torch.as_tensor(cached[name + "_scale"], device=raw["device"])
            else:
                fit = value[observed].double()
                center = fit.mean(0)
                scale = ((fit - center).square().mean()).sqrt()
                del fit
            require(center.shape == (width,) and torch.isfinite(center).all(), "Invalid AG center")
            require(scale.ndim == 0 and torch.isfinite(scale) and scale > 0, "Degenerate AG block")
            normalizers[name + "_center"] = center.cpu().numpy()
            normalizers[name + "_scale"] = scale.cpu().numpy()
            value.sub_(center.float()).div_(scale.float())
            value.masked_fill_(~mask[:, None], 0)
            require(torch.isfinite(value).all(), "Nonfinite normalized AG feature")
            data["blocks"][name], data["masks"][name] = value, mask
            audit[name] = {"width": width, "FIT_observed": len(observed), "scale": float(scale),
                           "normalization": "FIT coordinate mean and shared complete-block centered RMS",
                           "second_log1p": False, "PCA": False, "position_pooling": False}
    if not verification:
        np.savez_compressed(args.out / "ag_normalizers.npz", **normalizers)
        base.write_json(args.out / "ag_input_audit.json", audit)
    return data


def initialize(seed, spec, raw):
    model = repair.initialize(seed, {n: int(v.shape[1]) for n, v in raw["blocks"].items()},
                              device=raw["device"], **{k: spec[k] for k in
                              ("node_initializer", "sampler_noise_enabled", "freeze_delta_projection")})
    require(model.context_selector.sampler_noise_enabled is spec["sampler_noise_enabled"], "Sampler flag not installed")
    require(model.delta_projection.weight.requires_grad == (not spec["freeze_delta_projection"]), "Alignment trainability not installed")
    return model


def load_weights(model, spec, path, device, expect_repair):
    initial_delta = model.delta_projection.weight.detach().clone()
    payload = torch.load(path, map_location=device, weights_only=False)
    if expect_repair:
        require(payload["repair_config"] == spec and payload["base_arm"] == spec["base_arm"], "Checkpoint mechanism changed")
        require(payload["model_config"] == model.repair_config, "Model constructor configuration changed")
    else:
        require(payload["arm"] == spec["base_arm"] and not spec["freeze_delta_projection"], "Original comparator mechanism mismatch")
    model.load_state_dict(payload["state_dict"], strict=True)
    if spec["freeze_delta_projection"]:
        require(torch.equal(initial_delta, model.delta_projection.weight), "Reloaded frozen map differs from original seeded map")


def prepare(args, verification=False):
    require(base.sha(Path(frozen.__file__)) == FROZEN_PANEL_SHA, "Frozen experiment source changed")
    raw = frozen.prepare(args)
    hashes = raw["hashes"]
    for module in (repair,):
        hashes[str(Path(module.__file__))] = base.sha(Path(module.__file__))
    hashes[str(Path(__file__))] = base.sha(Path(__file__))
    checked_run(PRIOR, PRIOR_MANIFEST_SHA, hashes)
    check_file(PRIOR / "tune_freeze.json", PRIOR_FREEZE_SHA, hashes)
    prior_epochs = panel.read_json(PRIOR / "tune_freeze.json")["epochs"]
    if args.phase == "repairs":
        require(args.decision is not None, "A reviewed diagnostic decision is required")
        decision = panel.read_json(args.decision)
        hashes[str(args.decision)] = base.sha(args.decision)
        chosen = decision["selected_repairs"]
        require(chosen and len(chosen) == len(set(chosen)) and set(chosen) <= set(REPAIRS), "Only isolated declared repairs are allowed")
        for kind in ("diagnostic_manifest", "diagnostic_tune", "diagnostic_verification"):
            check_file(Path(decision[kind + "_path"]), decision[kind + "_sha256"], hashes)
        diagnostic = panel.read_json(decision["diagnostic_manifest_path"])
        verification_receipt = panel.read_json(decision["diagnostic_verification_path"])
        diagnostic_root = Path(decision["diagnostic_manifest_path"]).parent
        require(Path(decision["diagnostic_verification_path"]).parent == diagnostic_root, "Verification belongs to a different diagnostic run")
        require(verification_receipt["verified"] is True and verification_receipt["github_sha"] == diagnostic["github_sha"] == decision["diagnostic_git_sha"], "Diagnostic verification/source mismatch")
        require(str(diagnostic["run_id"]) == str(decision["diagnostic_run_id"]), "Diagnostic run ID mismatch")
        require(diagnostic["outputs_sha256"].get(decision["diagnostic_tune_path"]) == decision["diagnostic_tune_sha256"], "TUNE diagnostic is not bound by its manifest")
        require(diagnostic["files_sha256"].get(str(PRIOR / "manifest.json")) == PRIOR_MANIFEST_SHA, "Diagnostic uses a different baseline run")
        freeze_path = diagnostic_root / "tune_diagnostic_freeze.json"
        check_file(freeze_path, diagnostic["outputs_sha256"][str(freeze_path)], hashes)
        diagnostic_freeze = panel.read_json(freeze_path)
        require(diagnostic_freeze["HOLD_truth_opened"] is False and diagnostic_freeze["TUNE_diagnostics_sha256"] == decision["diagnostic_tune_sha256"], "Invalid diagnostic TUNE freeze")
        require(all(isinstance(decision["reasons"].get(a), str) and decision["reasons"][a].strip() for a in chosen), "Each repair requires a diagnostic reason")
        specs = {a: dict(REPAIRS[a]) for a in chosen}
        comparisons = {a: "baseline_" + specs[a]["base_arm"] for a in chosen}
        controls = {}
        for a, spec in specs.items():
            name = comparisons[a]
            baseline_epoch = prior_epochs[spec["base_arm"]]
            require(baseline_epoch in EPOCHS, "Original selected epoch changed")
            controls[name] = {"spec": {**spec, "freeze_delta_projection": False, "sampler_noise_enabled": True},
                              "run": PRIOR, "source_arm": spec["base_arm"], "epochs": (baseline_epoch,)}
        datasets = {"raw": raw}
    else:
        require(args.mechanism is not None and args.mechanism_sha and args.repair_manifest_sha,
                "AG requires a pinned selected-mechanism receipt and repair manifest hash")
        check_file(args.mechanism, args.mechanism_sha, hashes)
        ref = panel.read_json(args.mechanism)
        source = Path(ref["run_path"])
        require(ref["manifest_sha256"] == args.repair_manifest_sha, "Repair manifest identity mismatch")
        checked_run(source, args.repair_manifest_sha, hashes)
        check_file(source / "repair_selection.json", ref["selection_sha256"], hashes)
        selection = panel.read_json(source / "repair_selection.json")
        selected = selection["selected_arm"]
        require(selected is not None and selected in REPAIRS, "No eligible repair: explicit reviewed fallback required before AG")
        spec = selection["specs"][selected]
        require(spec == REPAIRS[selected], "Selected mechanism differs from the declared isolated repair")
        specs = {"full_ag": {**spec, "node_initializer": "alphagenome"}}
        comparisons = {"full_ag": "raw_selected"}
        controls = {"raw_selected": {"spec": spec, "run": source, "source_arm": selected,
                                     "epochs": (selection["epochs"][selected],)}}
        datasets = {"raw": raw, "alphagenome": full_ag(args, raw, verification)}
    return raw, datasets, specs, comparisons, controls


def compare_saved(outputs, folder):
    errors = {}
    for split in SPLITS:
        with np.load(folder / (split + ".npz"), allow_pickle=False) as saved:
            require(set(saved.files) == set(outputs[split]), "Prediction schema changed")
            np.testing.assert_array_equal(saved["perts"].astype(str), outputs[split]["perts"])
            for field, value in outputs[split].items():
                if field != "perts":
                    error = float(np.max(np.abs(value - saved[field])))
                    require(error == 0., f"Nonexact replay: {folder}/{split}/{field}: {error}")
                    errors[split + "/" + field] = error
    return errors


def save(model, name, spec, seed, epoch, data, args, history=None, source=None):
    folder = args.out / "runs" / name / str(seed) / str(epoch)
    folder.mkdir(parents=True)
    outputs, diagnostics = frozen.predictions(model, spec["base_arm"], data)
    replay = compare_saved(outputs, source.parent) if source else None
    checkpoint = folder / "model.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arm": name, "base_arm": spec["base_arm"], "repair_config": spec,
                "model_config": model.repair_config,
                "seed": seed, "epoch": epoch, "history": history,
                "source_checkpoint": str(source) if source else None}, checkpoint)
    for split, values in outputs.items():
        np.savez_compressed(folder / (split + ".npz"), **values)
    row = {"arm": name, "base_arm": spec["base_arm"], "repair_config": spec, "seed": seed, "epoch": epoch,
           "checkpoint": str(checkpoint), "checkpoint_sha256": base.sha(checkpoint), "reused_weights": source is not None,
           "baseline_exact_replay": replay, "diagnostics": diagnostics, "training": history[-1] if history else None,
           "tune_PearsonDelta": float(panel.pearson_delta(outputs["tune"]["gene_delta"], data["truth_tune"]))}
    base.write_json(folder / "result.json", row)
    print("CONTEXT_CHECKPOINT", json.dumps({k: row[k] for k in ("arm", "seed", "epoch", "tune_PearsonDelta")}), flush=True)
    return row


def train(name, spec, seed, raw, data, args):
    model = initialize(seed, spec, raw)
    initial_delta = model.delta_projection.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    order_rng = torch.Generator(device=data["device"]).manual_seed(seed + 29)
    sampler_rng = torch.Generator(device=data["device"]).manual_seed(seed + 173)
    history, checkpoints = [], {}
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(data["device"])
    for epoch in range(1, EPOCHS[-1] + 1):
        model.train()
        order = torch.randperm(len(data["memory"]), generator=order_rng, device=data["device"])
        totals, counts, fallback, gradients = [], [], [], []
        for start in range(0, len(order), base.BATCH):
            idx = order[start:start + base.BATCH]
            r = frozen.forward(model, spec["base_arm"], data, data["indices"]["fit"], sampler_rng)
            terms = frozen.loss_terms(model, spec["base_arm"], data, idx, r)
            require(torch.isfinite(torch.stack(list(terms.values()))).all(), "Nonfinite repair loss")
            opt.zero_grad(set_to_none=True)
            terms["total"].backward()
            if epoch == 1 and start == 0:
                observation = {"arm": name, "seed": seed, "elapsed_seconds": time.monotonic() - started,
                               "peak_GiB": torch.cuda.max_memory_allocated(data["device"]) / 2**30,
                               "parameters": sum(p.numel() for p in model.parameters()),
                               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
                base.write_json(args.out / f"first_backward_{name}_{seed}.json", observation)
                print("CONTEXT_FIRST_BACKWARD", json.dumps(observation), flush=True)
            gradients.append(model.context_selector.score.weight.grad.detach().norm())
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.GRAD_CLIP, error_if_nonfinite=True)
            opt.step()
            totals.append(torch.stack([v.detach() for v in terms.values()]))
            counts.append(r["counts"].float().mean().detach())
            fallback.append(r["fallback"].float().mean().detach())
        if spec["freeze_delta_projection"]:
            require(torch.equal(initial_delta, model.delta_projection.weight), "Frozen seeded alignment map changed")
        row = dict(zip(terms, torch.stack(totals).mean(0).cpu().tolist()), epoch=epoch,
                   train_selected_mean=float(torch.stack(counts).mean().cpu()), train_fallback=float(torch.stack(fallback).mean().cpu()),
                   selector_gradient_norm=float(torch.stack(gradients).mean().cpu()), elapsed_seconds=time.monotonic() - started)
        require(row["selector_gradient_norm"] > 0, "Selector receives no task gradient")
        history.append(row)
        print("CONTEXT_EPOCH", json.dumps({"arm": name, "seed": seed, **row}), flush=True)
        if epoch in EPOCHS:
            checkpoints[str(epoch)] = save(model, name, spec, seed, epoch, data, args, history)
    return checkpoints


def select(results, specs, comparisons):
    epochs = {a: max((int(e) for e in rows[str(SEEDS[0])]), key=lambda e:
                    np.mean([rows[str(s)][str(e)]["tune_PearsonDelta"] for s in SEEDS])) for a, rows in results.items()}
    selected = {a: {str(s): rows[str(s)][str(epochs[a])] for s in SEEDS} for a, rows in results.items()}
    means = {a: float(np.mean([r["tune_PearsonDelta"] for r in rows.values()])) for a, rows in selected.items()}
    contrasts = {}
    for a, comparator in comparisons.items():
        gains = [selected[a][str(s)]["tune_PearsonDelta"] - selected[comparator][str(s)]["tune_PearsonDelta"] for s in SEEDS]
        contrasts[a] = {"comparator": comparator, "mean_TUNE_gain": float(np.mean(gains)),
                        "seed_wins": sum(g > 0 for g in gains), "eligible": bool(np.mean(gains) > 0 and sum(g > 0 for g in gains) >= 2)}
    eligible = [a for a in specs if contrasts[a]["eligible"]]
    chosen = max(eligible, key=means.get) if eligible else None
    return {"epochs": epochs, "mean_TUNE": means, "contrasts": contrasts, "selected_arm": chosen, "specs": specs,
            "epoch_selection_policy": "New-arm maximum mean TUNE over 8/16/32; each cached comparator epoch is already frozen",
            "canonical_seed": SEEDS[0], "hold_truth_opened": False, "production_promotion": False}, selected


def verify(args):
    manifest = panel.read_json(args.out / "manifest.json")
    for p, expected in {**manifest["files_sha256"], **manifest["outputs_sha256"]}.items():
        require(base.sha(Path(p)) == expected, "Input/source/output changed: " + p)
    raw, datasets, _, _, _ = prepare(args, verification=True)
    summary = panel.read_json(args.out / "summary.json")
    errors = {}
    for name, rows in summary["all_checkpoints"].items():
        for seed, checkpoints in rows.items():
            for epoch, row in checkpoints.items():
                spec = row["repair_config"]
                model = initialize(int(seed), spec, raw)
                load_weights(model, spec, row["checkpoint"], raw["device"], expect_repair=True)
                outputs, _ = frozen.predictions(model, spec["base_arm"], datasets[spec["node_initializer"]])
                errors[name + "/" + seed + "/" + epoch] = compare_saved(outputs, Path(row["checkpoint"]).parent)
                del model
    base.write_json(args.out / "runner_verification.json", {"verified": True, "models": len(errors), "exact_replay": True,
                    "max_absolute_errors": errors, "host": platform.node(), "github_sha": os.environ.get("GITHUB_SHA")})
    print("CONTEXT_VERIFIED", len(errors), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", choices=("repairs", "ag"), default="repairs")
    p.add_argument("--decision", type=Path)
    p.add_argument("--mechanism", type=Path)
    p.add_argument("--mechanism-sha")
    p.add_argument("--repair-manifest-sha")
    p.add_argument("--original", type=Path, default=frozen.control.ORIGINAL)
    p.add_argument("--cache", type=Path, default=panel.CACHE)
    p.add_argument("--stack", type=Path, default=panel.SOURCE / "stack")
    p.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    p.add_argument("--assets", type=Path, default=frozen.control.ORIGINAL / "assets/assets.npz")
    p.add_argument("--asset-metadata", type=Path, default=frozen.control.ORIGINAL / "assets/metadata.json")
    p.add_argument("--deg", type=Path, default=base.EXP / "sparse_hetero_inputs/deg_assets.npz")
    p.add_argument("--deg-metadata", type=Path, default=base.EXP / "sparse_hetero_inputs/metadata.json")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args)
        return
    require(not args.out.exists() or not any(args.out.iterdir()), "Fresh output directory required")
    args.out.mkdir(parents=True, exist_ok=True)
    raw, datasets, specs, comparisons, controls = prepare(args)
    policy = {"phase": args.phase, "arms": specs, "comparisons": comparisons, "seeds": list(SEEDS), "epochs": list(EPOCHS),
              "new_fits": len(specs) * len(SEEDS), "loss": "Unmodified frozen loss_terms per base_arm",
              "optimizer": {"lr": base.LR, "weight_decay": base.WD, "batch": base.BATCH, "clip": base.GRAD_CLIP},
              "selection": "Positive paired mean TUNE and >=2/3 wins against each arm's own cached comparator",
              "hold_status": "Previously observed development HOLD; no new truth read before selection freeze",
              "production_promotion": False, "no_cell_level_reads": True}
    base.write_json(args.out / "predeclared_policy.json", policy)
    base.write_json(args.out / "input_audit.json", raw["input_audit"])
    np.savez_compressed(args.out / "raw_normalizers.npz", **raw["normalizers"])
    results = {a: {} for a in [*controls, *specs]}
    for name, item in controls.items():
        for seed in SEEDS:
            results[name][str(seed)] = {}
            for epoch in item["epochs"]:
                source = item["run"] / "runs" / item["source_arm"] / str(seed) / str(epoch) / "model.pt"
                require(str(source) in raw["hashes"], "Cached checkpoint lacks a verified source identity")
                model = initialize(seed, item["spec"], raw)
                load_weights(model, item["spec"], source, raw["device"], expect_repair=item["run"] != PRIOR)
                results[name][str(seed)][str(epoch)] = save(model, name, item["spec"], seed, epoch, raw, args, source=source)
                del model
    for seed in SEEDS:
        for name, spec in specs.items():
            results[name][str(seed)] = train(name, spec, seed, raw, datasets[spec["node_initializer"]], args)
    selection, selected = select(results, specs, comparisons)
    selection.update(source_run=str(PRIOR), github_sha=os.environ.get("GITHUB_SHA"), run_id=os.environ.get("GITHUB_RUN_ID"))
    base.write_json(args.out / "repair_selection.json", selection)
    with np.load(raw["scoring"], allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str), raw["perts"]["hold"])
        truth = np.asarray(z["global_delta_hold"], np.float32)
    scores, aggregate = {}, {}
    for name, rows in selected.items():
        values = []
        for seed in SEEDS:
            row = rows[str(seed)]
            with np.load(Path(row["checkpoint"]).parent / "hold.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["perts"].astype(str), raw["perts"]["hold"])
                values.append(panel.pearson_rows(z["gene_delta"], truth))
            row["hold_PearsonDelta"] = float(values[-1].mean())
            base.write_json(Path(row["checkpoint"]).parent / "result.json", row)
        scores[name] = np.stack(values)
        aggregate[name] = {s: {"mean": float(np.mean([r[s + "_PearsonDelta"] for r in rows.values()])),
                              "sample_sd": float(np.std([r[s + "_PearsonDelta"] for r in rows.values()], ddof=1))} for s in ("tune", "hold")}
    uncertainty = {a: panel.paired_uncertainty(scores[a], scores[b]) for a, b in comparisons.items()}
    summary = {"selection": selection, "aggregate": aggregate, "paired_hold_uncertainty": uncertainty,
               "all_checkpoints": results, "new_fits": policy["new_fits"], "production_promotion": False}
    base.write_json(args.out / "summary.json", summary)
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=raw["perts"]["hold"], seeds=np.asarray(SEEDS), **scores)
    outputs = {str(p): base.sha(p) for p in args.out.rglob("*") if p.is_file() and p.suffix != ".log"}
    base.write_json(args.out / "manifest.json", {"files_sha256": raw["hashes"], "outputs_sha256": outputs,
                    "github_sha": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
                    "host": platform.node(), "torch": torch.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name()})
    base.write_json(args.out / "repair_selection.ref.json", {"run_path": str(args.out), "phase": args.phase,
                    "selection_sha256": base.sha(args.out / "repair_selection.json"), "summary_sha256": base.sha(args.out / "summary.json"),
                    "manifest_sha256": base.sha(args.out / "manifest.json"), "github_sha": os.environ.get("GITHUB_SHA")})
    print("CONTEXT_FINAL", json.dumps({"selection": selection, "aggregate": aggregate, "uncertainty": uncertainty}), flush=True)


if __name__ == "__main__":
    main()
