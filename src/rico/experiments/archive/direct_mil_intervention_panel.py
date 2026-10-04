"""Paired intervention timing test with frozen single-cell teacher and retrieval.

Exactly one paired seed and 32 full-FIT optimizer steps. This is a mechanism
screen, not a training-budget-matched replacement for historical minibatch fits.
HOLD targets are first materialized after the TUNE selection receipt is saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from rico.experiments.archive import direct_mil_sparse_hetero_panel as frozen
from rico.experiments.archive import direct_mil_context_repair_panel as repair_panel
from rico.experiments.archive import direct_mil_intervention_model as architecture

base, panel = frozen.base, frozen.panel
SEED, ARMS, STEPS, SPLITS = 123460, ("early", "late"), (8, 16, 32), frozen.SPLITS


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor_state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def config(args):
    return {"hidden": 128, "layers": 4, "seed": SEED, "arms": list(ARMS),
            "checkpoint_steps": list(STEPS), "chunk_size": args.chunk_size,
            "optimizer": {"lr": base.LR, "weight_decay": base.WD, "grad_clip": base.GRAD_CLIP},
            "loss": {"coefficient_MSE": 1., "coefficient_one_minus_corr": .2, "teacher_identity": 1.},
            "training_unit": "one exact full-FIT optimizer step; chunking bounds activation memory",
            "teacher_memory": "frozen FIT single-cell teacher keys and 210D response coefficients",
            "query_donor_consistency": "same arm and learned encoder, complete donor gradients",
            "selection": "per-arm maximum TUNE over steps 8/16/32; then arm maximum TUNE; ties prefer earliest step and late arm",
            "HOLD": "previously observed development HOLD; no labels opened before this run's selection",
            "production_promotion": False}


def prepare(args, verification=False):
    raw = frozen.prepare(args)
    data = repair_panel.full_ag(args, raw, verification=verification)
    for module in (architecture, repair_panel, repair_panel.repair):
        path = Path(module.__file__)
        data["hashes"][str(path)] = base.sha(path)
    data["hashes"][str(Path(__file__))] = base.sha(Path(__file__))
    # FIT gene PD is diagnostic only; use predicted controls, with the existing
    # frozen correction's in-sample FIT regression explicitly retained.
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as response:
        shift_fit = np.asarray(response["gene_shift_fit"], np.float32)
    with np.load(args.stack / "ctrl19_holdout.npz", allow_pickle=False) as control:
        ctrl_fit = np.asarray(control["ctrl19_fit"], np.float32)
        decoder = np.asarray(control["cluster_decoder"], np.float32)
        predicted = data["controls"][data["indices"]["fit"]].cpu().numpy() @ decoder
    data["shifts"] = dict(data["shifts"])
    data["shifts"]["fit"] = panel._ridge_predict(ctrl_fit, shift_fit, predicted, data["shift_penalty"])
    with np.load(data["scoring"], allow_pickle=False) as scoring:
        data["truth_fit"] = np.asarray(scoring["global_delta_fit"], np.float32)
        np.testing.assert_array_equal(scoring["perts_fit"].astype(str), data["perts"]["fit"])
    require(data["truth_fit"].shape == data["shifts"]["fit"].shape, "FIT gene axes differ")
    return data


def initialize(data):
    base.seed_all(SEED + 23)
    return architecture.Model({k: int(v.shape[1]) for k, v in data["blocks"].items()},
                              hidden=128, layers=4).to(data["device"])


@torch.no_grad()
def predictions(model, arm, data, chunk_size, message_scale=1.0):
    model.eval()
    context = model.context(data["blocks"], data["masks"], data["edges"])
    all_rows = torch.arange(data["n_nodes"], device=data["device"])
    identity = torch.cat([model.encode(context, data["edges"], data["controls"],
                                      all_rows[start:start + chunk_size], arm, message_scale=message_scale)
                          for start in range(0, len(all_rows), chunk_size)])
    query = model.query(identity, data["controls"])
    fit_z = identity[data["indices"]["fit"]]
    outputs, diagnostics, weights = {}, {}, {}
    for split in SPLITS:
        rows = data["indices"][split]
        z, q = identity[rows], query[rows]
        self_idx = torch.arange(len(rows), device=rows.device) if split == "fit" else None
        logits = panel.retrieval_logits(q, z, fit_z, data["keys"], self_idx=self_idx)
        weight = logits.softmax(1)
        coef = (weight @ data["memory"]).cpu().numpy().astype(np.float32)
        values = {"perts": data["perts"][split], "coefficients": coef,
                  "identity_z": z.cpu().numpy(), "student_query": q.cpu().numpy(),
                  "gene_delta": np.asarray(coef @ data["decoder"].T + data["shifts"][split], np.float32)}
        require(all(np.isfinite(v).all() for k, v in values.items() if k != "perts"), "Nonfinite prediction")
        outputs[split], weights[split] = values, weight
        diagnostics[split] = {"identity": frozen.stats(z), "query": frozen.stats(q),
                              "donor_entropy": float(-(weight * weight.clamp_min(1e-30).log()).sum(1).mean()),
                              "maximum_donor_weight_mean": float(weight.max(1).values.mean())}
    diagnostics["FIT_loo_coefficient_rowcorr"] = float(panel.pearson_rows(
        outputs["fit"]["coefficients"], data["memory"].cpu().numpy()).mean())
    diagnostics["FIT_loo_gene_PearsonDelta"] = float(panel.pearson_delta(outputs["fit"]["gene_delta"], data["truth_fit"]))
    diagnostics["FIT_correction_caveat"] = "predicted Control64; correction ridge fitted on these FIT labels"
    return outputs, diagnostics, weights


def save(model, arm, step, data, args, history, initial_sha):
    folder = args.out / "runs" / arm / str(SEED) / str(step)
    folder.mkdir(parents=True)
    cfg = config(args)
    checkpoint = folder / "model.pt"
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "arm": arm, "step": step, "seed": SEED, "config": cfg,
               "config_sha256": digest_json(cfg), "initial_state_sha256": initial_sha,
               "source_hashes": dict(data["hashes"]), "github_sha": os.environ.get("GITHUB_SHA"),
               "history": history}
    torch.save(payload, checkpoint)
    outputs, diagnostics, _ = predictions(model, arm, data, args.chunk_size)
    for split, values in outputs.items():
        np.savez_compressed(folder / (split + ".npz"), **values)
    row = {"arm": arm, "step": step, "seed": SEED, "checkpoint": str(checkpoint),
           "checkpoint_sha256": base.sha(checkpoint), "initial_state_sha256": initial_sha,
           "diagnostics": diagnostics, "training": history[-1],
           "tune_PearsonDelta": float(panel.pearson_delta(outputs["tune"]["gene_delta"], data["truth_tune"]))}
    base.write_json(folder / "result.json", row)
    print("INTERVENTION_CHECKPOINT", json.dumps({k: row[k] for k in ("arm", "step", "tune_PearsonDelta")}), flush=True)
    return row


def train(arm, data, args, expected_initial=None):
    model = initialize(data)
    initial_sha = tensor_state_digest(model)
    if expected_initial is not None:
        require(initial_sha == expected_initial, "Paired arm initial parameters differ")
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD, fused=True)
    history, checkpoints = [], {}
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(data["device"])
    for step in range(1, STEPS[-1] + 1):
        model.train()
        metrics = architecture.exact_train_step(model, data, arm, optimizer, args.chunk_size)
        row = {k: float(v.detach()) if isinstance(v, torch.Tensor) else v for k, v in metrics.items()}
        require(all(np.isfinite(v) for v in row.values() if isinstance(v, (float, int))), "Nonfinite training metric")
        row.update(step=step, elapsed_seconds=time.monotonic() - started,
                   peak_GiB=torch.cuda.max_memory_allocated(data["device"]) / 2**30)
        history.append(row)
        if step == 1:
            base.write_json(args.out / ("first_step_" + arm + ".json"), row)
        print("INTERVENTION_STEP", json.dumps({"arm": arm, **row}), flush=True)
        if step in STEPS:
            checkpoints[str(step)] = save(model, arm, step, data, args, history, initial_sha)
    del optimizer, model
    return checkpoints, initial_sha


def load_model(args, data, arm, step):
    folder = args.out / "runs" / arm / str(SEED) / str(step)
    model = initialize(data)
    checkpoint = torch.load(folder / "model.pt", map_location=data["device"], weights_only=False)
    require(checkpoint["arm"] == arm and checkpoint["step"] == step and checkpoint["seed"] == SEED, "Checkpoint identity changed")
    require(checkpoint["config"] == config(args) and checkpoint["config_sha256"] == digest_json(config(args)), "Checkpoint configuration changed")
    require(checkpoint["source_hashes"] == data["hashes"], "Checkpoint input/source hashes changed")
    require(checkpoint["initial_state_sha256"] == tensor_state_digest(model), "Initialization replay changed")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model, folder


def compare_saved(outputs, folder):
    errors = {}
    for split, values in outputs.items():
        with np.load(folder / (split + ".npz"), allow_pickle=False) as saved:
            require(set(saved.files) == set(values), "Prediction fields changed")
            np.testing.assert_array_equal(saved["perts"].astype(str), values["perts"])
            for field, value in values.items():
                if field == "perts":
                    continue
                error = float(np.max(np.abs(saved[field] - value)))
                require(error <= 1e-5, f"Checkpoint replay mismatch {split}/{field}: {error}")
                errors[split + "/" + field] = error
    return errors


def empty_edges(data):
    empty = torch.empty(0, dtype=torch.long, device=data["device"])
    edges = {r: (empty, empty, torch.empty(0, device=data["device"])) for r in frozen.RELATIONS}
    return frozen.architecture.prepare_edges(edges, data["n_nodes"], data["device"])


def paired_uncertainty(early, late):
    difference = np.asarray(early, np.float64) - np.asarray(late, np.float64)
    require(difference.ndim == 1 and np.isfinite(difference).all(), "Invalid paired HOLD scores")
    rng = np.random.default_rng(SEED)
    samples = difference[rng.integers(len(difference), size=(2000, len(difference)))].mean(1)
    return {"mean_paired_delta": float(difference.mean()),
            "ci95_perturbations_given_one_seed": np.quantile(samples, [.025, .975]).tolist(),
            "n_seeds": 1, "n_perturbations": len(difference), "bootstrap_draws": 2000,
            "caveat": "Descriptive perturbation bootstrap; does not measure seed, selection, or split uncertainty. HOLD previously observed."}


@torch.no_grad()
def mechanism_diagnostics(model, arm, data, reference):
    rows = torch.cat([data["indices"][s].sort().values[:16] for s in ("fit", "tune")])
    n, edges = data["n_nodes"], data["edges"]
    context = model.context(data["blocks"], data["masks"], edges)
    signal = model.signal(context, edges, data["controls"], rows, "late")
    target = torch.arange(n, device=rows.device)[None] == rows[:, None]
    distance = torch.full_like(target, -1, dtype=torch.long).masked_fill(target, 0)
    union = torch.cat([torch.stack((edges.relations[r][1], edges.relations[r][0])) for r in frozen.RELATIONS], 1)
    adjacency = torch.sparse_coo_tensor(union, torch.ones(union.shape[1], device=rows.device), (n, n)).coalesce()
    frontier = target
    for hop in range(1, 5):
        frontier = (torch.sparse.mm(adjacency, frontier.float().T).T > 0) & (distance < 0)
        distance.masked_fill_(frontier, hop)
    layers = []
    def observe(layer_index, value):
        energy = value.square().mean(-1)
        groups = {"target": target, "non_target": ~target, **{f"hop_{k}": distance == k for k in range(1, 5)},
                  "unreached_within_4_hops": distance < 0}
        layers.append({"layer": layer_index, "groups": {name: {
            "node_target_pairs": int(mask.sum()),
            "signal_RMS": float(energy[mask].mean().sqrt()) if mask.any() else None,
            "active_fraction": float((energy[mask] > 1e-12).float().mean()) if mask.any() else None}
            for name, mask in groups.items()}})
    observe(0, signal)
    if arm == "early":
        stride = 2 + len(frozen.RELATIONS)
        for step, layer in enumerate(model.layers):
            pre, gates, *alphas = context[2 + step * stride:2 + (step + 1) * stride]
            signal = layer.propagate(signal, pre, gates, alphas, edges)
            observe(step + 1, signal)
    with torch.enable_grad():
        z = torch.as_tensor(reference["fit"]["identity_z"], device=data["device"]).detach().requires_grad_(True)
        _, terms = architecture.objective(model, z, data)
        teacher = torch.autograd.grad(terms["teacher_identity"], z, retain_graph=True)[0]
        response = torch.autograd.grad(terms["coefficient_MSE"] + .2 * terms["coefficient_corr_loss"], z)[0]
    denominator = teacher.norm() * response.norm()
    gradient = {"teacher_gradient_L2": float(teacher.norm()), "response_gradient_L2": float(response.norm()),
                "cosine": float((teacher * response).sum() / denominator) if denominator > 0 else None,
                "FIT_rows_with_opposing_nonzero_gradients": int(((teacher * response).sum(1) < 0).sum()),
                "FIT_rows": len(z),
                "interpretation": "Gradients of teacher loss and MSE+0.2*corr loss with respect to all FIT identity outputs z, including response donor roles; not encoder-parameter gradient agreement."}
    return {"sample_rule": "16 smallest graph indices in each of FIT and TUNE; no outcome selection",
            "sample_graph_rows": rows.cpu().tolist(), "hop_definition": "shortest directed distance in union of supplied typed edges; unreachable means not reached within four hops",
            "active_definition": "mean squared signal across latent coordinates > 1e-12",
            "late_interpretation": "intervention inserted after graph propagation; only initialization signal exists",
            "signal_by_layer": layers, "encoder_output_gradient_agreement": gradient}


@torch.no_grad()
def functional_diagnostics(model, arm, data, args, truth_hold):
    reference, geometry, baseline_weights = predictions(model, arm, data, args.chunk_size)
    generator = torch.Generator(device=data["device"]).manual_seed(SEED + 811)
    permutation = torch.randperm(data["n_nodes"], device=data["device"], generator=generator)
    shuffled = {**data, "blocks": {k: v[permutation] for k, v in data["blocks"].items()},
                "masks": {k: v[permutation] for k, v in data["masks"].items()}}
    no_graph = {**data, "edges": empty_edges(data)}
    report = {"geometry": geometry, "mechanism": mechanism_diagnostics(model, arm, data, reference), "lesions": {},
              "permutation_sha256": hashlib.sha256(permutation.cpu().numpy().tobytes()).hexdigest(),
              "interpretation": "inference lesions measure reliance, not causal validity; all FIT donors recomputed"}
    truths = {"fit": data["truth_fit"], "tune": data["truth_tune"], "hold": truth_hold}
    for lesion, altered, message_scale in (("AG_gene_assignment_permuted", shuffled, 1.0),
                                          ("intervention_transmission_removed", data, 0.0),
                                          ("all_graph_messages_removed", no_graph, 1.0)):
        outputs, changed_geometry, changed_weights = predictions(model, arm, altered, args.chunk_size, message_scale)
        if lesion == "intervention_transmission_removed" and arm == "late":
            require(all(np.array_equal(reference[s][k], outputs[s][k]) for s in SPLITS
                        for k in reference[s]), "Late arm incorrectly depends on intervention transmission")
        report["lesions"][lesion] = {"geometry": changed_geometry, "splits": {}}
        for split in SPLITS:
            original = reference[split]
            values = outputs[split]
            weight_delta = changed_weights[split] - baseline_weights[split]
            coefficient_delta = values["coefficients"] - original["coefficients"]
            before = panel.pearson_delta(original["gene_delta"], truths[split])
            after = panel.pearson_delta(values["gene_delta"], truths[split])
            report["lesions"][lesion]["splits"][split] = {
                "reference_PearsonDelta": float(before), "lesion_PearsonDelta": float(after),
                "PearsonDelta_change": float(after - before),
                "donor_weight_mean_row_L1_change": float(weight_delta.abs().sum(1).mean()),
                "coefficient_mean_row_L2_change": float(np.linalg.norm(coefficient_delta, axis=1).mean()),
                "gene_prediction_RMS_change": float(np.sqrt(np.mean((values["gene_delta"] - original["gene_delta"]) ** 2))),
                "identity_mean_row_L2_change": float(np.linalg.norm(values["identity_z"] - original["identity_z"], axis=1).mean()),
                "query_mean_row_L2_change": float(np.linalg.norm(values["student_query"] - original["student_query"], axis=1).mean())}
            folder = args.out / "diagnostic_predictions" / arm / lesion
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / (split + ".npz"), **values)
    return report


def verify(args):
    manifest = panel.read_json(args.out / "manifest.json")
    for path, expected in {**manifest["files_sha256"], **manifest["outputs_sha256"]}.items():
        require(base.sha(Path(path)) == expected, "Changed source/input/output: " + path)
    data = prepare(args, verification=True)
    freeze = panel.read_json(args.out / "tune_freeze.json")
    require(freeze["hold_truth_opened"] is False, "Invalid TUNE selection receipt")
    errors = {}
    for arm in ARMS:
        model, folder = load_model(args, data, arm, freeze["steps"][arm])
        outputs, _, _ = predictions(model, arm, data, args.chunk_size)
        errors[arm] = compare_saved(outputs, folder)
        del model
    base.write_json(args.out / "runner_verification.json", {"verified": True, "models": len(ARMS),
                    "max_absolute_errors": errors, "tolerance": 1e-5, "host": platform.node(),
                    "github_sha": os.environ.get("GITHUB_SHA")})
    print("INTERVENTION_VERIFIED", json.dumps(errors), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=frozen.control.ORIGINAL)
    parser.add_argument("--cache", type=Path, default=panel.CACHE)
    parser.add_argument("--stack", type=Path, default=panel.SOURCE / "stack")
    parser.add_argument("--freeze", type=Path, default=Path("configs/frozen_direct_mil_1500_clean_2026-09-25.json"))
    parser.add_argument("--assets", type=Path, default=frozen.control.ORIGINAL / "assets/assets.npz")
    parser.add_argument("--asset-metadata", type=Path, default=frozen.control.ORIGINAL / "assets/metadata.json")
    parser.add_argument("--deg", type=Path, default=base.EXP / "sparse_hetero_inputs/deg_assets.npz")
    parser.add_argument("--deg-metadata", type=Path, default=base.EXP / "sparse_hetero_inputs/metadata.json")
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    require(args.chunk_size > 0, "Positive chunk size required")
    if args.verify:
        verify(args)
        return
    require(not args.out.exists() or not any(args.out.iterdir()), "Fresh output directory required")
    args.out.mkdir(parents=True, exist_ok=True)
    base.write_json(args.out / "predeclared_policy.json", config(args))
    data = prepare(args)
    base.write_json(args.out / "input_audit.json", data["input_audit"])
    results, initial_sha = {}, None
    for arm in ARMS:
        results[arm], initial_sha = train(arm, data, args, initial_sha)
    steps = {a: max(STEPS, key=lambda step: results[a][str(step)]["tune_PearsonDelta"]) for a in ARMS}
    selected = {a: results[a][str(steps[a])] for a in ARMS}
    chosen = max(("late", "early"), key=lambda a: selected[a]["tune_PearsonDelta"])
    freeze = {"steps": steps, "selected_arm": chosen, "seed": SEED,
              "TUNE": {a: selected[a]["tune_PearsonDelta"] for a in ARMS},
              "hold_truth_opened": False, "production_promotion": False}
    base.write_json(args.out / "tune_freeze.json", freeze)
    # First materialization of HOLD labels occurs only after writing selection.
    with np.load(data["scoring"], allow_pickle=False) as scoring:
        truth_hold = np.asarray(scoring["global_delta_hold"], np.float32)
        np.testing.assert_array_equal(scoring["perts_hold"].astype(str), data["perts"]["hold"])
    hold_scores, diagnostics = {}, {}
    for arm in ARMS:
        row = selected[arm]
        model, folder = load_model(args, data, arm, steps[arm])
        with np.load(folder / "hold.npz", allow_pickle=False) as prediction:
            hold_scores[arm] = panel.pearson_rows(prediction["gene_delta"], truth_hold)
        row["hold_PearsonDelta"] = float(hold_scores[arm].mean())
        base.write_json(folder / "result.json", row)
        diagnostics[arm] = functional_diagnostics(model, arm, data, args, truth_hold)
        base.write_json(args.out / ("diagnostics_" + arm + ".json"), diagnostics[arm])
        del model
    uncertainty = paired_uncertainty(hold_scores["early"], hold_scores["late"])
    np.savez_compressed(args.out / "hold_row_scores.npz", perts=data["perts"]["hold"], **hold_scores)
    summary = {"selection": freeze, "selected_results": selected, "all_checkpoints": results,
               "early_minus_late_hold_uncertainty": uncertainty, "new_fits": 2,
               "production_promotion": False, "diagnostics": diagnostics}
    base.write_json(args.out / "summary.json", summary)
    outputs = {str(p): base.sha(p) for p in args.out.rglob("*") if p.is_file()}
    base.write_json(args.out / "manifest.json", {"files_sha256": data["hashes"], "outputs_sha256": outputs,
                    "host": platform.node(), "github_sha": os.environ.get("GITHUB_SHA"),
                    "run_id": os.environ.get("GITHUB_RUN_ID"), "gpu": torch.cuda.get_device_name()})
    print("INTERVENTION_FINAL", json.dumps({"selection": freeze,
          "scores": {a: {k: selected[a][k] for k in ("tune_PearsonDelta", "hold_PearsonDelta")} for a in ARMS},
          "uncertainty": uncertainty}), flush=True)


if __name__ == "__main__":
    main()
