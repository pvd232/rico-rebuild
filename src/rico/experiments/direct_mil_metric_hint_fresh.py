"""Fresh function distillation with internal representations and exact continuation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_metric_broad_fresh as broad

aligned, fresh, kl, metric = broad.aligned, broad.fresh, broad.kl, broad.metric
parent, base, prior, panel = broad.parent, broad.base, broad.prior, broad.panel
SEED, GAIN, PENALTY = broad.SEED, broad.GAIN, broad.PENALTY
make_model = aligned.make_model
EPOCHS = (8, 16, 32, 64, 96)
ARMS = {
    "continue_broad1_lr1": dict(continued=True, hint_weight=0., lr=.0001),
    "continue_broad1_lr3": dict(continued=True, hint_weight=0., lr=.0003),
    "fresh_hints01": dict(continued=False, hint_weight=.1, lr=.001),
    "fresh_hints1": dict(continued=False, hint_weight=1., lr=.001),
}
EXPECTED_CHECKPOINTS = 25
PREVIOUS = base.EXP / "metric_broad_fresh/36363365740-1"
CONTINUATION = "training_states/random_broad1_e96.pt"
BASE_CONFIG = dict(architecture="dense_orthogonal", identity="frozen_student", response=0., augmentation=1., repeats=4, warmup=0)


@contextmanager
def capture(encoder):
    """Read actual forward activations without changing the model computation."""
    values = {}
    def first(module, inputs, output):
        values["graph_state"] = inputs[0][:, -64:]
        values["linear0"] = output
    def named(name):
        def hook(module, inputs, output):
            values[name] = output
        return hook
    handles = [encoder.student.body[0].register_forward_hook(first),
               encoder.student.body[2].register_forward_hook(named("normalized_hidden")),
               encoder.student.body[3].register_forward_hook(named("linear1")),
               encoder.student.proto.register_forward_hook(named("prequery"))]
    try:
        yield values
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def oracle_targets(frozen, context, graph):
    targets = {"query": [], "logits": []}
    hints = {}
    for start in range(0, len(context["memory"]), 128):
        idx = torch.arange(start, min(start + 128, len(context["memory"])), device=context["memory"].device)
        with capture(frozen.encoder) as intermediate:
            value = frozen(context, graph, "fit", idx, exclude_self=True)
        for name in targets:
            targets[name].append(value[name].detach())
        for name, value in intermediate.items():
            hints.setdefault(name, []).append(value.detach())
    targets = {name: torch.cat(values) for name, values in targets.items()}
    hints = {name: torch.cat(values) for name, values in hints.items()}
    scale = {name: value.square().mean().clamp_min(1e-4) for name, value in hints.items()}
    return targets, hints, scale


def hint_loss(actual, target, scales):
    if actual.keys() != target.keys() or any(value.requires_grad for value in target.values()):
        raise RuntimeError("Hint targets must match and be detached")
    return torch.stack([F.mse_loss(actual[name], target[name]) / scales[name] for name in actual]).mean()


def loss_terms(model, frozen, context, graph, idx, targets, hints, hint_scales, scales, generator, hint_weight):
    with capture(model.encoder) as live_hints:
        value = model(context, graph, "fit", idx, exclude_self=True)
    identity = 1 - F.cosine_similarity(value["query"], targets["query"][idx], dim=1).mean()
    donor_kl = aligned.distribution_kl(value["logits"], targets["logits"][idx], idx)
    real_hint = hint_loss(live_hints, {name: values[idx] for name, values in hints.items()}, hint_scales)
    x = context["features"]["fit"][idx]
    g = {name: values[idx] for name, values in graph["fit"].items()}
    repeated_x = x.repeat(4, 1)
    repeated_g = {name: value.repeat((4,) + (1,) * (value.ndim - 1)) for name, value in g.items()}
    repeated_idx = idx.repeat(4)
    xa, ga = aligned.augment(repeated_x, repeated_g, scales, 1., generator)
    with torch.no_grad(), capture(frozen.encoder) as reference_hints:
        oracle = aligned.oracle_forward(frozen, context, xa, ga, repeated_idx)
    with capture(model.encoder) as synthetic_hints:
        student = aligned.batch_forward(model, context, xa, ga, repeated_idx)
    aug_identity = 1 - F.cosine_similarity(student["query"], oracle["query"], dim=1).mean()
    aug_kl = aligned.distribution_kl(student["logits"], oracle["logits"], repeated_idx)
    aug_hint = hint_loss(synthetic_hints, reference_hints, hint_scales)
    loss = .5 * (identity + aug_identity) + .5 * (donor_kl + aug_kl) + hint_weight * .5 * (real_hint + aug_hint)
    return loss, dict(identity=identity, donor_kl=donor_kl, augmentation_identity=aug_identity,
                      augmentation_kl=aug_kl, real_hint=real_hint, augmentation_hint=aug_hint)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "predictions", "training_states"):
        (out / name).mkdir()
    policy = panel.read_json(Path("configs/direct_mil_architecture_policy.json"))
    if policy["ensembles_permitted"] or policy["max_active_students"] != 1:
        raise RuntimeError("Single-model policy mismatch")
    context, graph, truth, shifts, decoder = parent.setup(out)
    fresh.compare_previous(context, out)
    if base.sha(Path(broad.__file__)) != base.sha(PREVIOUS / "code/src/rico/experiments/direct_mil_metric_broad_fresh.py"):
        raise RuntimeError("Previous continuation implementation drift")
    previous_manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    if base.sha(PREVIOUS / CONTINUATION) != previous_manifest["files_sha256"][CONTINUATION]:
        raise RuntimeError("Continuation optimizer state drift")
    shutil.copyfile(PREVIOUS / CONTINUATION, out / "continuation_state.pt")
    for name in ("results.json", "runner_verification.json", "cloud_results.ref.json"):
        shutil.copyfile(PREVIOUS / name, out / ("broad_control_" + name))
    continuation = torch.load(out / "continuation_state.pt", map_location=context["memory"].device, weights_only=True)
    if continuation["epoch"] != 96 or continuation["arm"] != "random_broad1":
        raise RuntimeError("Incorrect continuation origin")
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    frozen = make_model(context, "frozen", "warm", initial).eval()
    targets, hints, hint_scales = oracle_targets(frozen, context, graph)
    bank = kl.reference_bank(frozen, context, graph)
    torch.save(parent.cpu_tree(targets), out / "fit_oracle_targets.pt")
    torch.save(parent.cpu_tree(hints), out / "fit_oracle_hints.pt")
    torch.save(parent.cpu_tree(hint_scales), out / "fit_hint_scales.pt")
    torch.save(parent.cpu_tree(bank), out / "fit_kl_reference.pt")
    scales = torch.load(PREVIOUS / "fit_augmentation_scales.pt", map_location=context["memory"].device, weights_only=True)
    shutil.copyfile(PREVIOUS / "fit_augmentation_scales.pt", out / "fit_augmentation_scales.pt")
    with torch.no_grad():
        baseline_weights = {s: frozen(context, graph, s, torch.arange(len(context["features"][s]), device=context["memory"].device))["weights"] for s in ("tune", "hold")}
    np.savez_compressed(out / "baseline_weights.npz", **{s: v.cpu().numpy() for s, v in baseline_weights.items()})
    base.write_json(out / "protocol.json", {
        "arms": ARMS, "seed": SEED, "phase_checkpoints": [0, *EPOCHS], "phase_epochs": 96,
        "continuation": "Verified random_broad1_e96: restore model, AdamW moments, shuffle RNG and augmentation RNG; two learning rates1e-4/3e-4, no reset",
        "fresh_hints": "Fully random student/GNN plus random orthogonal full metric; no trained inference weights copied. Same fresh initialization as earlier panels.",
        "hint_targets": "Frozen original student's graph state64, first Linear256, LayerNorm256, second Linear256 and pre-normalization query128, captured on actual forward calls",
        "hint_normalization": "Each hint MSE divided by its fixed FIT mean squared activation (min1e-4), then averaged across five layers; real and synthetic losses averaged",
        "loss": "0.5*(real query identity+synthetic identity)+0.5*(real KL+synthetic KL)+hint_weight*0.5*(real hints+synthetic hints)",
        "augmentation": "Same FIT-only broad1 setup: four synthetic inputs per real query, noise1FIT coordinate SD; observed graph nodes/topology unchanged",
        "fresh_lr": "1e-3 epochs1-32,3e-4 epochs33-64,1e-4 epochs65-96; continuations use their declared constant LR",
        "optimizer": "AdamW encoder WD1e-4, scorer WD0; real batch128; clip5",
        "fixed": "Response teacher, donor keys/coefficients, upstream descriptors, graph construction/seeds, decoder and control readout",
        "scope": "Fresh-initialized inference distillation/continuation, not independent discovery or fresh teacher training; no HOLD/TUNE inputs in optimizer steps",
        "selection": "HOLD development ranking; TUNE diagnostic; one model; original freeze unchanged"})
    rows, records, errors, history, training_files = [], [], {}, [], []
    original = fresh.checkpoint(out, frozen, context, graph, truth, shifts, decoder, baseline_weights,
                                "frozen", "frozen", "warm", 0., 0, records, rows)
    metric.check(errors, "parent/hold", rows[0]["hold_PD"], metric.CANONICAL_HOLD, 2e-6)
    for split in ("tune", "hold"):
        with np.load(parent.PARENT / "selected" / (split + ".npz"), allow_pickle=False) as saved:
            for field in ("coefficients", "gene_delta"):
                metric.check(errors, "parent/" + split + "/" + field, original[split][field], saved[field], 2e-6)
    for architecture, filename in (("dense", "fresh_initial_state.pt"), ("dense_orthogonal", "orthogonal_initial_state.pt")):
        model = make_model(context, architecture, "fresh")
        actual = parent.cpu_tree(model.state_dict())
        previous = torch.load(PREVIOUS / filename, map_location="cpu", weights_only=True)
        if actual.keys() != previous.keys() or any(not torch.equal(actual[name], previous[name]) for name in actual):
            raise RuntimeError("Fresh initialization differs from previous panel")
        torch.save(actual, out / filename)
    model = make_model(context, "dense_orthogonal", "fresh")
    idx = torch.arange(128, device=context["memory"].device)
    with capture(model.encoder) as captured:
        with_hooks = model(context, graph, "fit", idx, exclude_self=True)
    without_hooks = model(context, graph, "fit", idx, exclude_self=True)
    metric.check(errors, "hooks/prediction_parity", with_hooks["coefficients"].detach().cpu().numpy(), without_hooks["coefficients"].detach().cpu().numpy(), 0.)
    noise_a = torch.Generator(device=context["memory"].device).manual_seed(SEED + 620)
    noise_b = torch.Generator(device=context["memory"].device).manual_seed(SEED + 620)
    previous_loss, _, _ = broad.loss_terms(model, frozen, context, graph, idx, targets, scales, noise_a, BASE_CONFIG, 97)
    current_loss, _ = loss_terms(model, frozen, context, graph, idx, targets, hints, hint_scales, scales, noise_b, 0.)
    metric.check(errors, "continuation/loss_parity", current_loss.detach().cpu().numpy(), previous_loss.detach().cpu().numpy(), 1e-12)
    parameters = list(model.named_parameters())
    old_grad = torch.autograd.grad(previous_loss, [p for _, p in parameters], allow_unused=True)
    new_grad = torch.autograd.grad(current_loss, [p for _, p in parameters], allow_unused=True)
    for (name, _), left, right in zip(parameters, old_grad, new_grad, strict=True):
        if left is None or right is None:
            if left is not None or right is not None:
                raise RuntimeError("Continuation gradient path mismatch: " + name)
        else:
            metric.check(errors, "continuation/gradient/" + name, left.cpu().numpy(), right.cpu().numpy(), 1e-6)
    hint_only = hint_loss(captured, {name: value[idx] for name, value in hints.items()}, hint_scales)
    hint_only.backward()
    gradients = {"encoder": metric.gradient_norm(model.encoder.parameters()), "gnn_message": metric.gradient_norm(model.encoder.msg.parameters()),
                 "genept": metric.gradient_norm(model.encoder.text_projection.parameters()), "mixing": metric.gradient_norm([model.encoder.alpha_logit])}
    if any(p.grad is not None for p in frozen.parameters()):
        raise RuntimeError("Oracle received gradients")
    base.write_json(out / "preflight.json", {"errors": errors, "hint_gradient_norms": gradients,
        "targets_detached": True, "fresh_initialization_matches_previous": True,
        "continuation_sha256": base.sha(out / "continuation_state.pt")})
    del model, with_hooks, without_hooks, previous_loss, current_loss, hint_only
    for label, config in ARMS.items():
        model = make_model(context, "dense_orthogonal", "fresh")
        scorer = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": config["lr"], "weight_decay": .0001},
            {"params": scorer, "lr": config["lr"], "weight_decay": 0.}], fused=True)
        shuffle = torch.Generator(device=context["memory"].device).manual_seed(SEED + 29)
        noise = torch.Generator(device=context["memory"].device).manual_seed(SEED + 620)
        offset = 96 if config["continued"] else 0
        if config["continued"]:
            # Freshly load each branch so Adam moment tensors cannot be shared
            # and mutated by the preceding continuation branch.
            resume = torch.load(out / "continuation_state.pt", map_location=context["memory"].device, weights_only=True)
            model.load_state_dict(resume["model"])
            optimizer.load_state_dict(resume["optimizer"])
            shuffle.set_state(resume["shuffle_state"].cpu())
            noise.set_state(resume["noise_state"].cpu())
        fresh.checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                         label, "dense_orthogonal", "fresh", 1., offset, records, rows)
        rows[-1].update(starting_student_epochs=offset, phase_epochs=0, hint_weight=config["hint_weight"])
        if config["continued"]:
            previous_row = panel.read_json(PREVIOUS / "results.json")["best_per_arm"]["random_broad1"]
            metric.check(errors, "continuation/" + label, rows[-1]["hold_PD"], previous_row["hold_PD"], 1e-12)
        for phase_epoch in range(1, 97):
            lr = config["lr"] if config["continued"] else (.001 if phase_epoch <= 32 else (.0003 if phase_epoch <= 64 else .0001))
            for group in optimizer.param_groups:
                group["lr"] = lr
            order = torch.randperm(len(context["memory"]), generator=shuffle, device=context["memory"].device)
            model.train()
            sums, count = np.zeros(7, np.float64), 0
            for start in range(0, len(order), 128):
                idx = order[start:start + 128]
                loss, terms = loss_terms(model, frozen, context, graph, idx, targets, hints, hint_scales, scales, noise, config["hint_weight"])
                if not torch.isfinite(loss) or float(terms["donor_kl"].detach()) < -1e-10:
                    raise RuntimeError("Nonfinite loss or invalid KL")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                sums += len(idx) * np.asarray([float(loss.detach())] + [float(v.detach()) for v in terms.values()])
                count += len(idx)
            epoch = offset + phase_epoch
            history.append({"arm": label, "epoch": epoch, "phase_epoch": phase_epoch, "lr": lr, "hint_weight": config["hint_weight"],
                **dict(zip(("total", "identity", "donor_kl", "augmentation_identity", "augmentation_kl", "real_hint", "augmentation_hint"), (sums / count).tolist(), strict=True))})
            if phase_epoch in EPOCHS:
                fresh.checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                                 label, "dense_orthogonal", "fresh", 1., epoch, records, rows)
                rows[-1].update(starting_student_epochs=offset, phase_epochs=phase_epoch, hint_weight=config["hint_weight"])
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
                "fit_oracle_targets.pt", "fit_oracle_hints.pt", "fit_hint_scales.pt", "fit_augmentation_scales.pt",
                "fresh_initial_state.pt", "orthogonal_initial_state.pt", "continuation_state.pt",
                "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy", "shift_models.npz", "readout_parameters.npz",
                "parent_student.pt", "selected/student.pt", *training_files]
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": best, "frozen_baseline": rows[0],
        "best_per_arm": {arm: max((r for r in rows if r["arm"] == arm and r["phase_epochs"] > 0), key=lambda r: r["hold_PD"]) for arm in ARMS},
        "canonical_hold_error": abs(rows[0]["hold_PD"] - metric.CANONICAL_HOLD), "HOLD_used_for_selection": True,
        "selection_scope": "Fresh inference distillation and exact continuation, fixed teacher/upstream, FIT-only optimizer inputs"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "checkpoint_factory": "rico.experiments.direct_mil_metric_hint_fresh.make_model",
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
    _, actual_hints, actual_scales = oracle_targets(frozen, context, graph)
    saved_hints = torch.load(out / "fit_oracle_hints.pt", map_location=device, weights_only=True)
    saved_scales = torch.load(out / "fit_hint_scales.pt", map_location=device, weights_only=True)
    for name in actual_hints:
        metric.check(errors, "hints/" + name, actual_hints[name].cpu().numpy(), saved_hints[name].cpu().numpy(), 0.)
        metric.check(errors, "hint_scale/" + name, actual_scales[name].cpu().numpy(), saved_scales[name].cpu().numpy(), 0.)
    previous_manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    if base.sha(out / "continuation_state.pt") != previous_manifest["files_sha256"][CONTINUATION]:
        raise RuntimeError("Continuation state provenance mismatch")
    base.write_json(out / "runner_verification.json", {"verified": True, "fresh_process": True, "kl_reference_verified": True, "fresh_initialization_verified": True, "orthogonal_initialization_verified": True, "oracle_targets_verified": True, "oracle_hints_verified": True, "continuation_state_verified": True,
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
