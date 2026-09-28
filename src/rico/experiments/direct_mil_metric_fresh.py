"""Stronger donor KL and fresh student/GNN/shared-metric experiments.

Fresh means every trainable inference module starts without trained weights.
The response teacher, donor values, upstream descriptors and readout stay fixed.
"""
from __future__ import annotations

import argparse
import math
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rico.experiments import direct_mil_metric_kl as kl

metric, parent, base, prior, panel = kl.metric, kl.parent, kl.base, kl.prior, kl.panel
SEED = metric.SEED
GAIN, PENALTY = metric.GAIN, metric.PENALTY
PREVIOUS = base.EXP / "metric_kl/36360627277-1"
ARMS = {
    "warm_rank8_kl3": dict(architecture="rank8", initialization="warm", kl=3., epochs=8),
    "warm_rank8_kl10": dict(architecture="rank8", initialization="warm", kl=10., epochs=8),
    "warm_dense_kl1": dict(architecture="dense", initialization="warm", kl=1., epochs=8),
    "fresh_dense_kl0": dict(architecture="dense", initialization="fresh", kl=0., epochs=24),
    "fresh_dense_kl1": dict(architecture="dense", initialization="fresh", kl=1., epochs=24),
    "fresh_dense_anneal": dict(architecture="dense", initialization="fresh", kl=1., epochs=24),
}
EXPECTED_CHECKPOINTS = 28  # baseline + 3*4 warm + 3*(initial + 4 trained)


class DenseMetricStudent(metric.LearnedMetricStudent):
    """Same normalized 192D retrieval, with an unconstrained shared matrix."""

    def __init__(self, device, initialization):
        super().__init__(device, "metric_joint")
        del self.log_diagonal, self.left, self.right
        if initialization == "fresh":
            # GraphStudent's constructor has historical zero/identity blocks.
            # Explicitly reset every Linear, including those graph modules.
            metric.reference.set_seed(SEED + 807)
            for module in self.encoder.modules():
                if isinstance(module, (nn.Linear, nn.LayerNorm)):
                    module.reset_parameters()
            with torch.no_grad():
                nn.init.normal_(self.encoder.alpha_logit, mean=0., std=.1)
                self.initial_diagonal.fill_(1.)
            w = torch.randn(192, 192, device=device) / math.sqrt(192)
        elif initialization == "warm":
            w = torch.diag(self.initial_diagonal)
        else:
            raise ValueError(initialization)
        self.matrix = nn.Parameter(w)
        self.register_buffer("initial_matrix", w.detach().clone())

    def projection(self):
        return self.matrix

    def proximity(self):
        return (self.matrix - self.initial_matrix).square().sum() / self.initial_matrix.square().sum()


def make_model(context, architecture, initialization, initial=None):
    metric.reference.set_seed(SEED)
    if architecture == "frozen":
        return metric.make_model(context, "frozen", initial)
    if architecture == "rank8":
        if initialization != "warm":
            raise ValueError("Rank8 arms retain the matched original initialization")
        return metric.make_model(context, "metric_joint", initial)
    model = DenseMetricStudent(context["memory"].device, initialization)
    if initialization == "warm" and initial is not None:
        model.encoder.load_state_dict(initial)
    return model


def kl_weight(label, epoch):
    weight = ARMS[label]["kl"]
    if label == "fresh_dense_anneal":
        # Eight epochs to acquire the reference, eight to release it, eight free.
        weight *= max(0., min(1., (16 - epoch) / 8.))
    return weight


def checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
               label, architecture, initialization, weight, epoch, records, rows):
    name = label + "_e" + str(epoch)
    path = out / "checkpoints" / (name + ".pt")
    torch.save({"state_dict": parent.cpu_tree(model.state_dict()), "architecture": architecture,
                "initialization": initialization, "experiment_arm": label,
                "kl_weight": weight, "experiment_epochs": epoch}, path)
    metrics, predictions = metric.evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
    row = {"config": name, "arm": label, "architecture": architecture, "initialization": initialization,
           "kl_weight": weight, "experiment_epochs": epoch,
           "student_epochs": epoch + (17 if initialization == "warm" else 0),
           "seed": SEED, "active_models": 1, "response_gain": GAIN, "penalty": PENALTY,
           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "hold_delta_vs_frozen": metrics["hold_PD"] - metric.CANONICAL_HOLD, **metrics}
    rows.append(row)
    records.append({"config": name, "path": str(path.relative_to(out)), "sha256": base.sha(path)})
    for split, values in predictions.items():
        np.savez_compressed(out / "predictions" / (name + "_" + split + ".npz"), **values)
    prior.emit("CHECKPOINT", row)
    return predictions


def compare_previous(context, out):
    kl.compare_previous(context, out)
    report = Path("reports/metric_kl_20260927")
    for name in ("results.json", "model_manifest.json", "protocol.json", "runner_verification.json"):
        if base.sha(PREVIOUS / name) != base.sha(report / name):
            raise RuntimeError("Previous KL receipt mismatch: " + name)
        shutil.copyfile(PREVIOUS / name, out / ("previous_kl_" + name))
    if base.sha(Path(kl.__file__)) != base.sha(PREVIOUS / "code/src/rico/experiments/direct_mil_metric_kl.py"):
        raise RuntimeError("KL objective changed from preceding panel")
    manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    for name in ("graph/graph_tensors.pt", "parent_student.pt", "readout_parameters.npz"):
        if base.sha(PREVIOUS / name) != manifest["files_sha256"][name] or base.sha(out / name) != base.sha(PREVIOUS / name):
            raise RuntimeError("Previous KL inputs differ: " + name)
    contract = panel.read_json(out / "comparison_contract.json")
    contract.update(previous_kl_run="36360627277", previous_kl_source="38b0e3be967b601da57e1504cf418764773c5794",
                    changed="Matched rank8 KL3/10; dense warm control; dense fresh initialization and training schedules",
                    unchanged="Population, objective implementation, teacher, donor values, descriptors, graph inputs and readout")
    base.write_json(out / "comparison_contract.json", contract)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    (out / "predictions").mkdir()
    policy = panel.read_json(Path("configs/direct_mil_architecture_policy.json"))
    if policy["ensembles_permitted"] or policy["max_active_students"] != 1:
        raise RuntimeError("Single-model policy mismatch")
    context, graph, truth, shifts, decoder = parent.setup(out)
    compare_previous(context, out)
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    base.write_json(out / "protocol.json", {
        "arms": ARMS, "seed": SEED, "fresh_initialization_seed": SEED + 807,
        "warm_checkpoints": [1, 2, 4, 8], "fresh_checkpoints": [0, 4, 8, 16, 24],
        "fresh_scope": "Reset all student/GNN Linear modules; standard LayerNorm reset; alpha N(0,.1); shared W iid N(0,1/192). No trained inference weights loaded.",
        "fixed_scope": "Teacher and teacher FIT keys, donor values, upstream descriptors, graph topology/seeds, decoder, predicted controls and readout",
        "reference": "Original frozen epoch17 FIT self-excluded probabilities; detached and never refreshed",
        "kl_direction": "KL(reference||learned)", "matrix_proximity_weight": 0.,
        "loss": "raw coefficient MSE+0.2*(1-correlation)+1-cos(q128,teacher_key128)+lambda*donor_KL",
        "optimizer": "Fresh AdamW batch128 clip5; encoder WD1e-4 scorer WD0; warm encoder LR1e-4 scorer LR1e-3; fresh both LR1e-3 epochs1-16 then1e-4 epochs17-24",
        "anneal": "KL1 epochs1-8; linearly reduce to zero over epochs9-16; zero epochs17-24",
        "dense_projection": "Unconstrained192x192 shared W; normalize both projections; positive learned temperature initially1/9",
        "warm_dense_projection": "diag(sqrt(5)*I128,2*I64), exactly reproduces original logits; dense capacity control",
        "fresh_initialization_pairing": "All fresh arms start with bit-identical model parameters and use identical minibatch orders",
        "selection": "HOLD development ranking; TUNE diagnostic; single seed; original freeze unchanged",
        "ensembles_permitted": False, "max_active_students": 1,
    })
    records, rows, errors, history, preflight = [], [], {}, [], {}
    frozen = make_model(context, "frozen", "warm", initial).eval()
    bank = kl.reference_bank(frozen, context, graph)
    old_bank = torch.load(PREVIOUS / "fit_kl_reference.pt", map_location=context["memory"].device, weights_only=True)
    for field in bank:
        metric.check(errors, "reference/previous/" + field, bank[field].cpu().numpy(), old_bank[field].cpu().numpy(), 1e-12)
    torch.save(parent.cpu_tree(bank), out / "fit_kl_reference.pt")
    with torch.no_grad():
        baseline_weights = {s: frozen(context, graph, s, torch.arange(len(context["features"][s]), device=context["memory"].device))["weights"] for s in ("tune", "hold")}
    np.savez_compressed(out / "baseline_weights.npz", **{s: p.cpu().numpy() for s, p in baseline_weights.items()})
    original = checkpoint(out, frozen, context, graph, truth, shifts, decoder, baseline_weights,
                          "frozen", "frozen", "warm", 0., 0, records, rows)
    for split in ("tune", "hold"):
        with np.load(parent.PARENT / "selected" / (split + ".npz"), allow_pickle=False) as saved:
            for field in ("coefficients", "gene_delta"):
                metric.check(errors, "parent/" + split + "/" + field, original[split][field], saved[field], 2e-6)
    metric.check(errors, "parent/hold_score", rows[0]["hold_PD"], metric.CANONICAL_HOLD, 2e-6)
    fresh = make_model(context, "dense", "fresh")
    fresh_state = parent.cpu_tree(fresh.state_dict())
    torch.save(fresh_state, out / "fresh_initial_state.pt")
    for name, module in fresh.encoder.named_modules():
        if isinstance(module, nn.Linear) and torch.equal(module.weight.cpu(), initial[name + ".weight"]):
            raise RuntimeError("Fresh layer retained parent weights: " + name)
    if not torch.count_nonzero(fresh.encoder.student.body[0].weight[:, -64:]) or torch.equal(fresh.matrix, torch.diag(fresh.initial_diagonal)):
        raise RuntimeError("Fresh graph input or metric was not randomized")
    del fresh
    idx = torch.arange(128, device=context["memory"].device)
    for architecture, initialization in (("rank8", "warm"), ("dense", "warm"), ("dense", "fresh")):
        label = architecture + "_" + initialization
        model = make_model(context, architecture, initialization, initial)
        init_metrics, init_predictions = metric.evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
        if initialization == "warm":
            for split in ("tune", "hold"):
                metric.check(errors, "initial/" + label + "/" + split, init_predictions[split]["coefficients"], original[split]["coefficients"], 2e-6)
        else:
            for name, value in model.state_dict().items():
                if not torch.equal(value.cpu(), fresh_state[name]):
                    raise RuntimeError("Fresh initialization is not reproducible")
        value = model(context, graph, "fit", idx, exclude_self=True)
        value["live_query"].retain_grad()
        value["live_keys"].retain_grad()
        loss, terms = kl.objective(value, context["memory"][idx], context["keys"][idx], bank, idx, 1.)
        loss.backward()
        paths = {"query_projection_output": metric.gradient_norm([value["live_query"]]),
                 "donor_projection_output": metric.gradient_norm([value["live_keys"]]),
                 "encoder": metric.gradient_norm(model.encoder.parameters()),
                 "gnn_message": metric.gradient_norm(model.encoder.msg.parameters()),
                 "genept_projection": metric.gradient_norm(model.encoder.text_projection.parameters()),
                 "gnn_alpha": metric.gradient_norm([model.encoder.alpha_logit]),
                 "temperature": metric.gradient_norm([model.log_temperature_offset])}
        if architecture == "dense":
            paths["dense_projection"] = metric.gradient_norm([model.matrix])
        else:
            paths["projection_diagonal"] = metric.gradient_norm([model.log_diagonal])
            paths["projection_left"] = metric.gradient_norm([model.left])
        if torch.count_nonzero(value["weights"][torch.arange(len(idx), device=idx.device), idx]):
            raise RuntimeError("Self donation")
        preflight[label] = {"gradient_norms": paths, "initial_kl": float(terms["donor_kl"].detach()), "initial_hold": init_metrics["hold_PD"]}
        del model, value, loss
    base.write_json(out / "preflight.json", {"checks": preflight, "parity_errors": errors,
        "fresh_all_linear_weights_differ_from_trained_parent": True, "fresh_graph_input_randomized": True,
        "fresh_initial_state_sha256": base.sha(out / "fresh_initial_state.pt")})
    del frozen, original
    for label, config in ARMS.items():
        architecture, initialization = config["architecture"], config["initialization"]
        model = make_model(context, architecture, initialization, initial)
        if initialization == "fresh":
            for name, value in model.state_dict().items():
                if not torch.equal(value.cpu(), fresh_state[name]):
                    raise RuntimeError("Fresh arms have unpaired initial weights")
            checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                       label, architecture, initialization, kl_weight(label, 0), 0, records, rows)
        encoder_lr = .001 if initialization == "fresh" else .0001
        scorer = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("encoder.")]
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": encoder_lr, "weight_decay": .0001},
            {"params": scorer, "lr": .001, "weight_decay": 0.}], fused=True)
        generator = torch.Generator(device=context["memory"].device).manual_seed(SEED + 29)
        for epoch in range(1, config["epochs"] + 1):
            if initialization == "fresh" and epoch == 17:
                for group in optimizer.param_groups:
                    group["lr"] = .0001
            weight = kl_weight(label, epoch)
            model.train()
            order = torch.randperm(len(context["memory"]), generator=generator, device=context["memory"].device)
            sums = np.zeros(5, np.float64)
            count = 0
            for start in range(0, len(order), 128):
                idx = order[start:start + 128]
                value = model(context, graph, "fit", idx, exclude_self=True)
                loss, terms = kl.objective(value, context["memory"][idx], context["keys"][idx], bank, idx, weight)
                if not torch.isfinite(loss) or float(terms["donor_kl"].detach()) < -1e-10:
                    raise RuntimeError("Nonfinite loss or negative KL")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                sums += len(idx) * np.asarray([float(loss.detach())] + [float(t.detach()) for t in terms.values()])
                count += len(idx)
            history.append({"arm": label, "epoch": epoch, "kl_weight": weight,
                "encoder_lr": optimizer.param_groups[0]["lr"], "scorer_lr": optimizer.param_groups[1]["lr"],
                **dict(zip(("total", "coefficient_mse", "coefficient_correlation", "identity", "donor_kl"), (sums / count).tolist(), strict=True))})
            save_epochs = (4, 8, 16, 24) if initialization == "fresh" else (1, 2, 4, 8)
            if epoch in save_epochs:
                checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights,
                           label, architecture, initialization, weight, epoch, records, rows)
                base.write_json(out / "progress.json", {"rows": rows, "history": history})
        del model, optimizer
        torch.cuda.empty_cache()
    if len(rows) != EXPECTED_CHECKPOINTS:
        raise RuntimeError("Incomplete experiment panel")
    best = max(rows, key=lambda row: row["hold_PD"])
    record = next(r for r in records if r["config"] == best["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / record["path"], out / "selected/student.pt")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (best["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    required = ("inference_context.pt", "evaluation_arrays.npz", "baseline_weights.npz", "fit_kl_reference.pt",
                "fresh_initial_state.pt", "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy", "shift_models.npz",
                "readout_parameters.npz", "parent_student.pt", "selected/student.pt", "previous_kl_results.json")
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": best,
        "frozen_baseline": rows[0], "canonical_hold_error": abs(rows[0]["hold_PD"] - metric.CANONICAL_HOLD),
        "best_per_arm": {arm: max((r for r in rows if r["arm"] == arm and r["experiment_epochs"] > 0), key=lambda r: r["hold_PD"]) for arm in ARMS},
        "HOLD_used_for_selection": True, "selection_scope": "Single-seed bounded panel; fresh inference model with frozen teacher/upstream; original freeze unchanged"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "active_models": 1, "ensembles_permitted": False,
        "checkpoint_factory": "rico.experiments.direct_mil_metric_fresh.make_model",
        "architecture": best["architecture"], "initialization": best["initialization"],
        "parent_freeze": str(parent.FREEZE), "parent_freeze_sha256": base.sha(parent.FREEZE),
        "status": "EXPERIMENTAL_PANEL_WINNER; original go-forward unchanged"})
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"best": best})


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
    base.write_json(out / "runner_verification.json", {"verified": True, "fresh_process": True, "kl_reference_verified": True, "fresh_initialization_verified": True,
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
