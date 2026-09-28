"""Fresh inference: broader FIT function distillation and standard residual initialization."""
from __future__ import annotations

import argparse
import math
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_metric_aligned_fresh as aligned

fresh = aligned.fresh

kl, metric, parent, base, prior, panel = fresh.kl, fresh.metric, fresh.parent, fresh.base, fresh.prior, fresh.panel
SEED, GAIN, PENALTY = fresh.SEED, fresh.GAIN, fresh.PENALTY
EPOCHS = (8, 16, 32, 64, 96)
ARMS = {
    "canonical_original": dict(architecture="dense_orthogonal_canonical", identity="cell_teacher", response=1., augmentation=0., repeats=1, warmup=0),
    "random_broad05": dict(architecture="dense_orthogonal", identity="frozen_student", response=0., augmentation=.5, repeats=4, warmup=0),
    "random_broad1": dict(architecture="dense_orthogonal", identity="frozen_student", response=0., augmentation=1., repeats=4, warmup=0),
    "canonical_local": dict(architecture="dense_orthogonal_canonical", identity="frozen_student", response=0., augmentation=.1, repeats=1, warmup=0),
    "canonical_broad05": dict(architecture="dense_orthogonal_canonical", identity="frozen_student", response=0., augmentation=.5, repeats=4, warmup=0),
    "canonical_broad1": dict(architecture="dense_orthogonal_canonical", identity="frozen_student", response=0., augmentation=1., repeats=4, warmup=0),
    "canonical_alt_broad05": dict(architecture="dense_orthogonal_canonical_alt", identity="frozen_student", response=0., augmentation=.5, repeats=4, warmup=0),
}
INITIAL_FILES = {
    "dense": "fresh_initial_state.pt",
    "dense_orthogonal": "orthogonal_initial_state.pt",
    "dense_orthogonal_canonical": "canonical_initial_state.pt",
    "dense_orthogonal_canonical_alt": "canonical_alt_initial_state.pt",
}
EXPECTED_CHECKPOINTS = 1 + len(ARMS) * (1 + len(EPOCHS))
PREVIOUS = base.EXP / "metric_fresh/36361914830-1"


def make_model(context, architecture, initialization="fresh", initial=None):
    if architecture not in ("dense_orthogonal_canonical", "dense_orthogonal_canonical_alt"):
        return aligned.make_model(context, architecture, initialization, initial)
    model = aligned.make_model(context, "dense_orthogonal", "fresh")
    # Constructor-only initialization: no trained state is loaded here.
    model.encoder = metric.reference.graphmod.GraphStudent(context["memory"].device)
    if architecture.endswith("_alt"):
        metric.reference.set_seed(SEED + 1907)
        for module in model.encoder.student.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):
                module.reset_parameters()
        with torch.no_grad():
            model.encoder.student.body[0].weight[:, -64:].zero_()
    return model


batch_forward = aligned.batch_forward
oracle_forward = aligned.oracle_forward
distribution_kl = aligned.distribution_kl
augment = aligned.augment


def loss_terms(model, frozen, context, graph, idx, targets, scales, generator, config, epoch):
    value = model(context, graph, "fit", idx, exclude_self=True)
    target_key = context["keys"][idx] if config["identity"] == "cell_teacher" else targets["query"][idx]
    identity = 1 - F.cosine_similarity(value["query"], target_key, dim=1).mean()
    donor_kl = distribution_kl(value["logits"], targets["logits"][idx], idx)
    response = F.mse_loss(value["coefficients"], context["memory"][idx]) + .2 * (1 - base.rowcorr_t(value["coefficients"], context["memory"][idx]).mean())
    aug_identity, aug_kl = identity.new_zeros(()), donor_kl.new_zeros(())
    if config["augmentation"]:
        x = context["features"]["fit"][idx]
        g = {name: values[idx] for name, values in graph["fit"].items()}
        repeats = config["repeats"]
        xa_input = x.repeat(repeats, 1)
        ga_input = {name: value.repeat((repeats,) + (1,) * (value.ndim - 1)) for name, value in g.items()}
        augmented_idx = idx.repeat(repeats)
        xa, ga = augment(xa_input, ga_input, scales, config["augmentation"], generator)
        oracle = oracle_forward(frozen, context, xa, ga, augmented_idx)
        student = batch_forward(model, context, xa, ga, augmented_idx)
        aug_identity = 1 - F.cosine_similarity(student["query"], oracle["query"], dim=1).mean()
        aug_kl = distribution_kl(student["logits"], oracle["logits"], augmented_idx)
        identity_loss = .5 * (identity + aug_identity)
        kl_loss = .5 * (donor_kl + aug_kl)
    else:
        identity_loss, kl_loss = identity, donor_kl
    warmup = epoch <= config["warmup"]
    total = identity_loss if warmup else identity_loss + kl_loss + config["response"] * response
    return total, dict(identity=identity, donor_kl=donor_kl, response=response,
                      augmentation_identity=aug_identity, augmentation_kl=aug_kl), value


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "predictions", "training_states"):
        (out / name).mkdir()
    policy = panel.read_json(Path("configs/direct_mil_architecture_policy.json"))
    if policy["ensembles_permitted"] or policy["max_active_students"] != 1:
        raise RuntimeError("Single-model policy mismatch")
    context, graph, truth, shifts, decoder = parent.setup(out)
    fresh.compare_previous(context, out)
    contract = panel.read_json(out / "comparison_contract.json")
    contract.update(changed="Broader FIT augmentation at0.5/1SD with four synthetic inputs per real row, and standard fresh residual initialization versus fully randomized GNN",
                    unchanged="Inference architecture except metric initialization; original response teacher/keys, raw donor values, descriptors, graph topology/seeds, population and readout",
                    earlier_fresh_run="36361914830", fresh_encoder_initialization_paired=True)
    base.write_json(out / "comparison_contract.json", contract)
    if base.sha(Path(fresh.__file__)) != base.sha(PREVIOUS / "code/src/rico/experiments/direct_mil_metric_fresh.py"):
        raise RuntimeError("Previous inference architecture source changed")
    previous_aligned = base.EXP / "metric_aligned_fresh/36362793444-1"
    if base.sha(Path(aligned.__file__)) != base.sha(previous_aligned / "code/src/rico/experiments/direct_mil_metric_aligned_fresh.py"):
        raise RuntimeError("Aligned source control drift")
    for name in ("results.json", "runner_verification.json", "cloud_results.ref.json"):
        shutil.copyfile(previous_aligned / name, out / ("aligned_control_" + name))
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    frozen = make_model(context, "frozen", "warm", initial).eval()
    targets = {"query": [], "logits": []}
    with torch.no_grad():
        for start in range(0, len(context["memory"]), 128):
            idx = torch.arange(start, min(start + 128, len(context["memory"])), device=context["memory"].device)
            value = frozen(context, graph, "fit", idx, exclude_self=True)
            for name in targets:
                targets[name].append(value[name].detach())
        targets = {name: torch.cat(values) for name, values in targets.items()}
        baseline_weights = {s: frozen(context, graph, s, torch.arange(len(context["features"][s]), device=context["memory"].device))["weights"] for s in ("tune", "hold")}
    bank = kl.reference_bank(frozen, context, graph)
    torch.save(parent.cpu_tree(targets), out / "fit_oracle_targets.pt")
    torch.save(parent.cpu_tree(bank), out / "fit_kl_reference.pt")
    np.savez_compressed(out / "baseline_weights.npz", **{s: v.cpu().numpy() for s, v in baseline_weights.items()})
    scales = {"features": context["features"]["fit"].std(0, unbiased=False).clamp_min(1e-6)}
    scales.update({name: graph["fit"][name].std((0, 1), unbiased=False).clamp_min(1e-6) for name in ("seed", "text")})
    torch.save(parent.cpu_tree(scales), out / "fit_augmentation_scales.pt")
    base.write_json(out / "protocol.json", {
        "arms": ARMS, "seed": SEED, "checkpoints": [0, *EPOCHS], "epochs": 96,
        "scope": "Fresh inference weights; canonical residual initialization uses identity GNN message, zero GenePT and zero graph input block with mixing0.38. No trained inference weights loaded. Teacher/upstream/readout fixed.",
        "orthogonal_initialization": "Fresh matrix sampled by seeded QR. W^T W=I, neutral equal-block geometry, no old5/4weights. Temperature initially1/9, learned.",
        "aligned_identity": "Replace response-teacher key target with the frozen epoch17 student's actual query. Both identity and KL targets then come from the same predictor.",
        "augmentation": "Only FIT inputs: declared coordinate-SD noise on descriptors and unknown-node graph seed/text; observed nodes/topology/weights preserved. Repeats1 or4 per config; fixed oracle supplies synthetic targets; no observed-response target for synthetic rows.",
        "augmented_loss": "0.5*(real identity+augmented identity)+0.5*(real KL+augmented KL)+response_weight*real response loss; nonaugmented arms use real identity+real KL+response_weight*real response loss",
        "response_loss": "Raw coefficient MSE+0.2*(1-correlation)", "kl_weight": 1.,
        "staging": "No warmup: all selected arms train jointly from initialization for96epochs",
        "optimizer": "Fresh AdamW; both encoder/scorer LR1e-3 epochs1-32,3e-4 epochs33-64,1e-4 epochs65-96; encoder WD1e-4, scorer WD0; batch128 clip5",
        "training_data": "FIT only. No HOLD/TUNE features, responses, predictions or oracle targets enter optimizer steps.",
        "selection": "HOLD development ranking; TUNE diagnostic; single seed; original freeze unchanged",
        "ensembles_permitted": False, "active_models": 1})
    rows, records, errors, history, preflight = [], [], {}, [], {}
    original = fresh.checkpoint(out, frozen, context, graph, truth, shifts, decoder, baseline_weights,
                                "frozen", "frozen", "warm", 0., 0, records, rows)
    metric.check(errors, "parent/hold", rows[0]["hold_PD"], metric.CANONICAL_HOLD, 2e-6)
    for split in ("tune", "hold"):
        with np.load(parent.PARENT / "selected" / (split + ".npz"), allow_pickle=False) as saved:
            for field in ("coefficients", "gene_delta"):
                metric.check(errors, "parent/" + split + "/" + field, original[split][field], saved[field], 2e-6)
    initial_states = {}
    idx = torch.arange(128, device=context["memory"].device)
    for architecture in INITIAL_FILES:
        model = make_model(context, architecture)
        initial_states[architecture] = parent.cpu_tree(model.state_dict())
        filename = INITIAL_FILES[architecture]
        torch.save(initial_states[architecture], out / filename)
        previous = torch.load(PREVIOUS / "fresh_initial_state.pt", map_location="cpu", weights_only=True)
        if architecture in ("dense", "dense_orthogonal"):
            for name, value in model.encoder.state_dict().items():
                if not torch.equal(value.cpu(), previous["encoder." + name]):
                    raise RuntimeError("Random encoder initialization drift")
        else:
            for name, module in model.encoder.student.named_modules():
                if isinstance(module, torch.nn.Linear) and torch.equal(module.weight.cpu(), initial["student." + name + ".weight"]):
                    raise RuntimeError("Canonical initialization copied trained weights")
            if torch.count_nonzero(model.encoder.student.body[0].weight[:, -64:]) or torch.count_nonzero(model.encoder.text_projection.weight):
                raise RuntimeError("Canonical residual branch should start at zero")
            torch.testing.assert_close(model.encoder.msg.weight, torch.eye(64, device=context["memory"].device), rtol=0, atol=0)
            if abs(float(model.encoder.alpha_logit.detach().sigmoid()) - .38) > 1e-6:
                raise RuntimeError("Canonical mixing initialization drift")
        x = context["features"]["fit"][idx]
        g = {name: values[idx] for name, values in graph["fit"].items()}
        old_path = model(context, graph, "fit", idx, exclude_self=True)
        new_path = batch_forward(model, context, x, g, idx)
        metric.check(errors, "batch/" + architecture, new_path["coefficients"].detach().cpu().numpy(), old_path["coefficients"].detach().cpu().numpy())
        oracle = oracle_forward(frozen, context, x, g, idx)
        metric.check(errors, "oracle/query/" + architecture, oracle["query"].cpu().numpy(), targets["query"][idx].cpu().numpy())
        metric.check(errors, "kl/equivalence/" + architecture,
                     distribution_kl(new_path["logits"], oracle["logits"], idx).detach().cpu().numpy(),
                     kl.donor_kl(new_path["logits"], bank, idx).detach().cpu().numpy(), 1e-12)
        if architecture != "dense":
            w = model.matrix.detach()
            metric.check(errors, "orthogonal_gram", (w.T @ w).cpu().numpy(), np.eye(192), 2e-6)
            uq = F.normalize(torch.cat((new_path["query"], F.normalize(x[:, :64], dim=1)), 1), dim=1)
            uk = F.normalize(torch.cat((context["keys"], F.normalize(context["features"]["fit"][:, :64], dim=1)), 1), dim=1)
            neutral = 9. * (uq @ uk.T)
            finite = torch.isfinite(new_path["logits"])
            metric.check(errors, "orthogonal_neutral_logits", new_path["logits"][finite].detach().cpu().numpy(), neutral[finite].detach().cpu().numpy(), 1e-5)
        new_path["live_query"].retain_grad()
        new_path["live_keys"].retain_grad()
        loss = 1 - F.cosine_similarity(new_path["query"], oracle["query"], dim=1).mean() + distribution_kl(new_path["logits"], oracle["logits"], idx)
        loss.backward()
        preflight[architecture] = {"gradient_norms": {"encoder": metric.gradient_norm(model.encoder.parameters()),
            "gnn_message": metric.gradient_norm(model.encoder.msg.parameters()) if architecture in ("dense", "dense_orthogonal") else 0., "genept": metric.gradient_norm(model.encoder.text_projection.parameters()) if architecture in ("dense", "dense_orthogonal") else 0.,
            "matrix": metric.gradient_norm([model.matrix]), "temperature": metric.gradient_norm([model.log_temperature_offset]),
            "query_projection": metric.gradient_norm([new_path["live_query"]]), "donor_projection": metric.gradient_norm([new_path["live_keys"]])}}
        if torch.count_nonzero(new_path["weights"][torch.arange(len(idx), device=idx.device), idx]):
            raise RuntimeError("Self donation")
        del model, old_path, new_path, loss
    # Augmentation leaves real observed graph nodes byte-identical.
    generator = torch.Generator(device=context["memory"].device).manual_seed(SEED + 620)
    xa, ga = augment(x, g, scales, .1, generator)
    for name in ("seed", "text"):
        if not torch.equal(ga[name][g["observed"]], g[name][g["observed"]]):
            raise RuntimeError("Augmentation changed clamped observed nodes")
    if torch.equal(xa, x):
        raise RuntimeError("Inactive augmentation")
    base.write_json(out / "preflight.json", {"checks": preflight, "errors": errors, "oracle_targets_detached": True,
                                             "augmentation_fit_only": True, "observed_graph_nodes_unchanged": True})
    training_files = []
    for label, config in ARMS.items():
        model = make_model(context, config["architecture"])
        for name, value in model.state_dict().items():
            if not torch.equal(value.cpu(), initial_states[config["architecture"]][name]):
                raise RuntimeError("Unpaired fresh initialization")
        fresh.checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                         label, config["architecture"], "fresh", 0. if config["warmup"] else 1., 0, records, rows)
        scorer = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": .001, "weight_decay": .0001},
            {"params": scorer, "lr": .001, "weight_decay": 0.}], fused=True)
        shuffle = torch.Generator(device=context["memory"].device).manual_seed(SEED + 29)
        noise = torch.Generator(device=context["memory"].device).manual_seed(SEED + 620)
        for epoch in range(1, 97):
            lr = .001 if epoch <= 32 else (.0003 if epoch <= 64 else .0001)
            for group in optimizer.param_groups:
                group["lr"] = lr
            order = torch.randperm(len(context["memory"]), generator=shuffle, device=context["memory"].device)
            model.train()
            sums, count = np.zeros(6, np.float64), 0
            for start in range(0, len(order), 128):
                idx = order[start:start + 128]
                loss, terms, value = loss_terms(model, frozen, context, graph, idx, targets, scales, noise, config, epoch)
                if not torch.isfinite(loss) or float(terms["donor_kl"].detach()) < -1e-10:
                    raise RuntimeError("Nonfinite loss or invalid KL")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if "canonical" in config["architecture"] and epoch == 1 and start == 128:
                    # Zero input blocks intentionally gate residual-branch gradients
                    # on the first update. Require those paths to open on the next.
                    preflight[label + "/opened_graph_paths"] = {
                        "message": metric.gradient_norm(model.encoder.msg.parameters()),
                        "genept": metric.gradient_norm(model.encoder.text_projection.parameters()),
                        "mixing": metric.gradient_norm([model.encoder.alpha_logit]),
                    }
                    base.write_json(out / "preflight.json", {"checks": preflight, "errors": errors,
                        "oracle_targets_detached": True, "augmentation_fit_only": True,
                        "observed_graph_nodes_unchanged": True})
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                sums += len(idx) * np.asarray([float(loss.detach())] + [float(v.detach()) for v in terms.values()])
                count += len(idx)
            history.append({"arm": label, "epoch": epoch, "lr": lr, "query_only_warmup": epoch <= config["warmup"],
                **dict(zip(("total", "identity", "donor_kl", "response", "augmentation_identity", "augmentation_kl"), (sums / count).tolist(), strict=True))})
            if epoch in EPOCHS:
                fresh.checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                                 label, config["architecture"], "fresh", 0. if epoch <= config["warmup"] else 1., epoch, records, rows)
                path = "training_states/" + label + "_e" + str(epoch) + ".pt"
                torch.save({"model": parent.cpu_tree(model.state_dict()), "optimizer": optimizer.state_dict(), "epoch": epoch,
                            "shuffle_state": shuffle.get_state(), "noise_state": noise.get_state(), "arm": label}, out / path)
                training_files.append(path)
                base.write_json(out / "progress.json", {"rows": rows, "history": history})
        del model, optimizer
        torch.cuda.empty_cache()
    if len(rows) != EXPECTED_CHECKPOINTS:
        raise RuntimeError("Incomplete panel")
    best = max(rows, key=lambda row: row["hold_PD"])
    record = next(r for r in records if r["config"] == best["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / record["path"], out / "selected/student.pt")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (best["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    required = ["inference_context.pt", "evaluation_arrays.npz", "baseline_weights.npz", "fit_kl_reference.pt",
                "fit_oracle_targets.pt", "fit_augmentation_scales.pt", "fresh_initial_state.pt", "orthogonal_initial_state.pt",
                "canonical_initial_state.pt", "canonical_alt_initial_state.pt",
                "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy", "shift_models.npz", "readout_parameters.npz",
                "parent_student.pt", "selected/student.pt", *training_files]
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": best, "frozen_baseline": rows[0],
        "best_per_arm": {arm: max((r for r in rows if r["arm"] == arm and r["experiment_epochs"] > 0), key=lambda r: r["hold_PD"]) for arm in ARMS},
        "canonical_hold_error": abs(rows[0]["hold_PD"] - metric.CANONICAL_HOLD), "HOLD_used_for_selection": True,
        "selection_scope": "Fresh inference with fixed teacher/upstream; FIT-only distillation and one-seed HOLD development selection"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "checkpoint_factory": "rico.experiments.direct_mil_metric_broad_fresh.make_model",
        "active_models": 1, "ensembles_permitted": False, "status": "EXPERIMENTAL; original go-forward unchanged"})
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", best)


def verify(out):
    device = torch.device("cuda")
    manifest = panel.read_json(out / "model_manifest.json")
    result = panel.read_json(out / "results.json")
    preflight = panel.read_json(out / "run_checks.json")
    errors = {}
    for name, digest in manifest["files_sha256"].items():
        if base.sha(out / name) != digest:
            raise RuntimeError("Artifact drift: " + name)
    context = torch.load(out / "inference_context.pt", map_location=device, weights_only=True)
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=device, weights_only=True)
    with np.load(out / "evaluation_arrays.npz", allow_pickle=False) as z:
        truth = {s: z["truth_" + s] for s in ("tune", "hold")}
        shifts = {s: z["shift_" + s] for s in ("tune", "hold")}
        decoder = z["decoder"]
    with np.load(out / "baseline_weights.npz", allow_pickle=False) as z:
        baseline_weights = {s: torch.tensor(z[s], device=device) for s in ("tune", "hold")}
    with np.load(out / "readout_parameters.npz", allow_pickle=False) as p, np.load(out / "shift_models.npz", allow_pickle=False) as z:
        if float(p["response_gain"]) != GAIN:
            raise RuntimeError("Gain drift")
        for split in ("tune", "hold"):
            x = np.asarray(z["predicted_control_" + split], np.float64)
            deployed = np.asarray(np.concatenate((x, np.ones((len(x), 1))), 1) @ p["beta"], np.float32)
            metric.check(errors, "shift/" + split, deployed, shifts[split])
    for record in manifest["checkpoints"]:
        path = out / record["path"]
        if base.sha(path) != record["sha256"]:
            raise RuntimeError("Checkpoint drift")
        payload = torch.load(path, map_location=device, weights_only=True)
        model = make_model(context, payload["architecture"], payload["initialization"])
        model.load_state_dict(payload["state_dict"])
        metrics, predictions = metric.evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
        row = next(r for r in result["rows"] if r["config"] == record["config"])
        for field, value in metrics.items():
            metric.check(errors, record["config"] + "/" + field, value, row[field])
        for split in ("tune", "hold"):
            with np.load(out / "predictions" / (record["config"] + "_" + split + ".npz"), allow_pickle=False) as saved:
                for field, value in predictions[split].items():
                    metric.check(errors, record["config"] + "/" + split + "/" + field, value, saved[field])
            if row["config"] == result["best_observed"]["config"]:
                with np.load(out / "selected" / (split + ".npz"), allow_pickle=False) as saved:
                    metric.check(errors, "selected/" + split, predictions[split]["gene_delta"], saved["gene_delta"])
                if record["sha256"] != manifest["files_sha256"]["selected/student.pt"]:
                    raise RuntimeError("Selected checkpoint drift")
        del model
    if len(result["rows"]) != EXPECTED_CHECKPOINTS or any(r["active_models"] != 1 for r in result["rows"]):
        raise RuntimeError("Incomplete panel or ensemble")
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    frozen = make_model(context, "frozen", "warm", initial)
    actual_bank = kl.reference_bank(frozen, context, graph)
    saved_bank = torch.load(out / "fit_kl_reference.pt", map_location=device, weights_only=True)
    for field in actual_bank:
        metric.check(errors, "reference/" + field, actual_bank[field].cpu().numpy(), saved_bank[field].cpu().numpy(), 1e-12)
    fresh = make_model(context, "dense", "fresh")
    saved_fresh = torch.load(out / "fresh_initial_state.pt", map_location="cpu", weights_only=True)
    for name, value in fresh.state_dict().items():
        metric.check(errors, "fresh_initial/" + name, value.cpu().numpy(), saved_fresh[name].numpy(), 0.)
    orthogonal = make_model(context, "dense_orthogonal")
    saved_orthogonal = torch.load(out / "orthogonal_initial_state.pt", map_location="cpu", weights_only=True)
    for name, value in orthogonal.state_dict().items():
        metric.check(errors, "orthogonal_initial/" + name, value.cpu().numpy(), saved_orthogonal[name].numpy(), 0.)
    for architecture in ("dense_orthogonal_canonical", "dense_orthogonal_canonical_alt"):
        model = make_model(context, architecture)
        saved = torch.load(out / INITIAL_FILES[architecture], map_location="cpu", weights_only=True)
        for name, value in model.state_dict().items():
            metric.check(errors, "initial/" + architecture + "/" + name, value.cpu().numpy(), saved[name].numpy(), 0.)
    targets = torch.load(out / "fit_oracle_targets.pt", map_location=device, weights_only=True)
    for start in range(0, len(context["memory"]), 128):
        idx = torch.arange(start, min(start + 128, len(context["memory"])), device=device)
        with torch.no_grad():
            actual = frozen(context, graph, "fit", idx, exclude_self=True)
        metric.check(errors, "oracle/query/" + str(start), actual["query"].cpu().numpy(), targets["query"][idx].cpu().numpy(), 0.)
        finite = torch.isfinite(actual["logits"])
        if not torch.equal(finite, torch.isfinite(targets["logits"][idx])):
            raise RuntimeError("Oracle self-exclusion drift")
        metric.check(errors, "oracle/logits/" + str(start), actual["logits"][finite].cpu().numpy(), targets["logits"][idx][finite].cpu().numpy(), 0.)
    base.write_json(out / "runner_verification.json", {"verified": True, "fresh_process": True, "kl_reference_verified": True, "fresh_initialization_verified": True, "orthogonal_initialization_verified": True, "oracle_targets_verified": True, "canonical_initializations_verified": True,
        "max_error": max(errors.values()), "max_initialization_or_parent_error": max(preflight.values()),
        "model_count": len(manifest["checkpoints"]), "canonical_hold_error": result["canonical_hold_error"], "errors": errors})
    prior.emit("VERIFIED", {"max_error": max(errors.values()), "models": len(manifest["checkpoints"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if platform.node() != "mantra-rico-l4" or not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1)
    metric.reference.set_seed(SEED)
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
