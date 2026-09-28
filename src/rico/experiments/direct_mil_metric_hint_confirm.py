"""Fixed-recipe, fixed-epoch confirmation with a second fresh initialization."""
from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments import direct_mil_metric_hint_fresh as hint

aligned, fresh, kl, metric = hint.aligned, hint.fresh, hint.kl, hint.metric
parent, base, prior, panel = hint.parent, hint.base, hint.prior, hint.panel
SEED, GAIN, PENALTY = hint.SEED, hint.GAIN, hint.PENALTY
EXPECTED_CHECKPOINTS = 7
EPOCHS = (8, 16, 32, 64, 96)
PREVIOUS = base.EXP / "metric_hint_fresh/36364079584-1"
LABEL = "fresh_hints1_seed2"
ARCHITECTURE = "dense_orthogonal_seed2"


def make_model(context, architecture, initialization="fresh", initial=None):
    if architecture != ARCHITECTURE:
        return aligned.make_model(context, architecture, initialization, initial)
    model = aligned.make_model(context, "dense_orthogonal", "fresh")
    metric.reference.set_seed(SEED + 1807)
    for module in model.encoder.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):
            module.reset_parameters()
    generator = torch.Generator(device=context["memory"].device).manual_seed(SEED + 1907)
    with torch.no_grad():
        torch.nn.init.normal_(model.encoder.alpha_logit, mean=0., std=.1)
        q, r = torch.linalg.qr(torch.randn(192, 192, generator=generator, device=context["memory"].device))
        q = q * r.diag().sign()[None, :]
        model.matrix.copy_(q)
        model.initial_matrix.copy_(q)
    return model


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "predictions", "training_states"):
        (out / name).mkdir()
    policy = panel.read_json(Path("configs/direct_mil_architecture_policy.json"))
    if policy["ensembles_permitted"] or policy["max_active_students"] != 1:
        raise RuntimeError("Single-model policy mismatch")
    context, graph, truth, shifts, decoder = parent.setup(out)
    if base.sha(Path(hint.__file__)) != base.sha(PREVIOUS / "code/src/rico/experiments/direct_mil_metric_hint_fresh.py"):
        raise RuntimeError("Confirmed training objective source changed")
    previous_manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    if previous_manifest != panel.read_json(Path("reports/metric_hint_fresh_20260927/model_manifest.json")):
        raise RuntimeError("Previous manifest differs from its committed receipt")
    old_context = torch.load(PREVIOUS / "inference_context.pt", map_location="cpu", weights_only=True)
    for name in ("keys", "memory"):
        if not torch.equal(context[name].cpu(), old_context[name]):
            raise RuntimeError("Confirmation context drift: " + name)
    for split in ("fit", "tune", "hold"):
        if not torch.equal(context["features"][split].cpu(), old_context["features"][split]):
            raise RuntimeError("Confirmation descriptor drift: " + split)
    copied = ("fit_oracle_targets.pt", "fit_oracle_hints.pt", "fit_hint_scales.pt", "fit_kl_reference.pt",
              "fit_augmentation_scales.pt", "fresh_initial_state.pt", "orthogonal_initial_state.pt", "baseline_weights.npz")
    for name in copied:
        if base.sha(PREVIOUS / name) != previous_manifest["files_sha256"][name]:
            raise RuntimeError("Reference artifact drift: " + name)
        shutil.copyfile(PREVIOUS / name, out / name)
    for name in ("results.json", "runner_verification.json", "cloud_results.ref.json"):
        shutil.copyfile(PREVIOUS / name, out / ("hint_control_" + name))
    for name in ("graph/graph_tensors.pt", "readout_parameters.npz", "parent_student.pt"):
        if base.sha(out / name) != previous_manifest["files_sha256"][name]:
            raise RuntimeError("Confirmation input drift: " + name)
    device = context["memory"].device
    def load(name):
        return torch.load(out / name, map_location=device, weights_only=True)
    targets, hints, hint_scales, scales = [load(name) for name in ("fit_oracle_targets.pt", "fit_oracle_hints.pt", "fit_hint_scales.pt", "fit_augmentation_scales.pt")]
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    frozen = make_model(context, "frozen", "warm", initial).eval()
    with np.load(out / "baseline_weights.npz", allow_pickle=False) as z:
        baseline_weights = {s: torch.tensor(z[s], device=device) for s in ("tune", "hold")}
    base.write_json(out / "protocol.json", {
        "arm": LABEL, "primary_endpoint": "HOLD at fixed epoch96; no checkpoint selection for this confirmation",
        "scope": "Change only initial student/GNN weights and orthogonal matrix; same recipe, batches, synthetic-input RNG and frozen oracle as fresh_hints1",
        "encoder_seed": SEED + 1807, "orthogonal_seed": SEED + 1907,
        "first_encoder_seed": SEED + 807, "first_orthogonal_seed": SEED + 907,
        "objective": "Unchanged hint.loss_terms with hint_weight1 and broad1 FIT-only augmentation; no copied trained inference weights",
        "epochs": 96, "checkpoints": [0, *EPOCHS],
        "optimizer": "Fresh AdamW; encoder WD1e-4 scorer WD0; both LRs1e-3/3e-4/1e-4 in32epoch stages; real batch128; clip5",
        "fixed": "Response teacher, prior predictor used for distillation, donor data, descriptors, graph construction/seeds and readout",
        "training_splits": ["fit"], "ensembles_permitted": False, "active_models": 1})
    rows, records, errors, history, training_files = [], [], {}, [], []
    original = fresh.checkpoint(out, frozen, context, graph, truth, shifts, decoder, baseline_weights,
                                "frozen", "frozen", "warm", 0., 0, records, rows)
    metric.check(errors, "parent/hold", rows[0]["hold_PD"], metric.CANONICAL_HOLD, 2e-6)
    for split in ("tune", "hold"):
        with np.load(parent.PARENT / "selected" / (split + ".npz"), allow_pickle=False) as saved:
            for field in ("coefficients", "gene_delta"):
                metric.check(errors, "parent/" + split + "/" + field, original[split][field], saved[field], 2e-6)
    model = make_model(context, ARCHITECTURE)
    new_initial = parent.cpu_tree(model.state_dict())
    first_initial = torch.load(out / "orthogonal_initial_state.pt", map_location="cpu", weights_only=True)
    for name, module in model.encoder.named_modules():
        if isinstance(module, torch.nn.Linear):
            if torch.equal(module.weight.cpu(), first_initial["encoder." + name + ".weight"]) or torch.equal(module.weight.cpu(), initial[name + ".weight"]):
                raise RuntimeError("Confirmation must have fresh, different Linear weights: " + name)
    if torch.equal(model.matrix.cpu(), first_initial["matrix"]):
        raise RuntimeError("Confirmation metric was not reinitialized")
    torch.save(new_initial, out / "confirmation_initial_state.pt")
    base.write_json(out / "preflight.json", {"all_linear_weights_differ_from_first_initialization_and_trained_parent": True,
        "metric_initialization_differs": True, "errors": errors, "initial_sha256": base.sha(out / "confirmation_initial_state.pt")})
    fresh.checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                     LABEL, ARCHITECTURE, "fresh", 1., 0, records, rows)
    scorer = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": .001, "weight_decay": .0001},
        {"params": scorer, "lr": .001, "weight_decay": 0.}], fused=True)
    shuffle = torch.Generator(device=device).manual_seed(SEED + 29)
    noise = torch.Generator(device=device).manual_seed(SEED + 620)
    for epoch in range(1, 97):
        lr = .001 if epoch <= 32 else (.0003 if epoch <= 64 else .0001)
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = torch.randperm(len(context["memory"]), generator=shuffle, device=device)
        model.train()
        sums, count = np.zeros(7, np.float64), 0
        for start in range(0, len(order), 128):
            idx = order[start:start + 128]
            loss, terms = hint.loss_terms(model, frozen, context, graph, idx, targets, hints, hint_scales, scales, noise, 1.)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            sums += len(idx) * np.asarray([float(loss.detach())] + [float(v.detach()) for v in terms.values()])
            count += len(idx)
        history.append({"arm": LABEL, "epoch": epoch, "lr": lr, "hint_weight": 1.,
            **dict(zip(("total", "identity", "donor_kl", "augmentation_identity", "augmentation_kl", "real_hint", "augmentation_hint"), (sums / count).tolist(), strict=True))})
        if epoch in EPOCHS:
            fresh.checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                             LABEL, ARCHITECTURE, "fresh", 1., epoch, records, rows)
            path = "training_states/" + LABEL + "_e" + str(epoch) + ".pt"
            torch.save({"model": parent.cpu_tree(model.state_dict()), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "shuffle_state": shuffle.get_state(), "noise_state": noise.get_state(), "arm": LABEL}, out / path)
            training_files.append(path)
            base.write_json(out / "progress.json", {"rows": rows, "history": history})
    selected = next(r for r in rows if r["arm"] == LABEL and r["experiment_epochs"] == 96)
    record = next(r for r in records if r["config"] == selected["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / record["path"], out / "selected/student.pt")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (selected["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    required = ["inference_context.pt", "evaluation_arrays.npz", "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy",
                "shift_models.npz", "readout_parameters.npz", "parent_student.pt", "selected/student.pt",
                "confirmation_initial_state.pt", *copied, *training_files]
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": max(rows, key=lambda row: row["hold_PD"]),
        "selected_result": selected, "selected_fixed_epoch": selected, "frozen_baseline": rows[0],
        "best_per_arm": {LABEL: max((r for r in rows if r["arm"] == LABEL and r["experiment_epochs"] > 0), key=lambda r: r["hold_PD"])},
        "canonical_hold_error": abs(rows[0]["hold_PD"] - metric.CANONICAL_HOLD), "HOLD_used_for_selection": False,
        "selection_scope": "Fixed recipe and epoch96; second initialization on the same previously used development HOLD population"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": selected, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "checkpoint_factory": "rico.experiments.direct_mil_metric_hint_confirm.make_model",
        "active_models": 1, "ensembles_permitted": False, "status": "FIXED_EPOCH_CONFIRMATION; original go-forward unchanged"})
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", selected)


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
            if row["config"] == result["selected_result"]["config"]:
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
    _, actual_hints, actual_scales = hint.oracle_targets(frozen, context, graph)
    saved_hints = torch.load(out / "fit_oracle_hints.pt", map_location=device, weights_only=True)
    saved_scales = torch.load(out / "fit_hint_scales.pt", map_location=device, weights_only=True)
    for name in actual_hints:
        metric.check(errors, "hints/" + name, actual_hints[name].cpu().numpy(), saved_hints[name].cpu().numpy(), 0.)
        metric.check(errors, "hint_scale/" + name, actual_scales[name].cpu().numpy(), saved_scales[name].cpu().numpy(), 0.)
    second = make_model(context, ARCHITECTURE)
    saved_second = torch.load(out / "confirmation_initial_state.pt", map_location="cpu", weights_only=True)
    for name, value in second.state_dict().items():
        metric.check(errors, "confirmation_initial/" + name, value.cpu().numpy(), saved_second[name].numpy(), 0.)
    base.write_json(out / "runner_verification.json", {"verified": True, "fresh_process": True, "kl_reference_verified": True, "fresh_initialization_verified": True, "orthogonal_initialization_verified": True, "oracle_targets_verified": True, "oracle_hints_verified": True, "second_initialization_verified": True,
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
