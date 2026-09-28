"""Replace matrix proximity with a fixed FIT donor-distribution KL anchor.

The scorer architecture, optimizer and data are identical to the preceding
learned-metric panel. Frozen-reference distributions are training targets only.
Each deployed checkpoint contains one student and one learned retrieval metric.
"""
from __future__ import annotations

import argparse
import math
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_learned_metric as metric

parent, base, prior, panel = metric.parent, metric.base, metric.prior, metric.panel
SEED, EPOCHS = metric.SEED, metric.EPOCHS
PREVIOUS = base.EXP / "learned_metric/36359872005-1"
ARMS = {
    "metric_only_kl01": ("metric_only", .1),
    "metric_only_kl1": ("metric_only", 1.),
    "metric_joint_kl01": ("metric_joint", .1),
    "metric_joint_kl1": ("metric_joint", 1.),
}


@torch.no_grad()
def reference_bank(model, context, graph):
    """Frozen epoch-17 model, with each FIT query masked out of its donors."""
    model.eval()
    rows = []
    n = len(context["memory"])
    for start in range(0, n, 128):
        idx = torch.arange(start, min(start + 128, n), device=context["memory"].device)
        logits = model(context, graph, "fit", idx, exclude_self=True)["logits"]
        # Float64 avoids cancellation in KL very close to the exact initialization.
        rows.append(F.log_softmax(logits.double(), dim=1))
    log_prob = torch.cat(rows, 0).detach()
    probabilities = log_prob.exp().detach()
    if torch.count_nonzero(probabilities.diag()) or probabilities.requires_grad:
        raise RuntimeError("Invalid frozen self-excluded reference")
    torch.testing.assert_close(probabilities.sum(1), torch.ones(n, device=log_prob.device, dtype=torch.float64), rtol=0, atol=1e-12)
    # Zero log entries on the excluded diagonal prevent 0*(-inf) in the KL.
    log_prob = log_prob.clone()
    log_prob.fill_diagonal_(0.)
    return {"probabilities": probabilities, "log_probabilities": log_prob}


def donor_kl(logits, bank, idx):
    if bank["probabilities"].requires_grad or bank["log_probabilities"].requires_grad:
        raise RuntimeError("Reference distribution must be detached")
    log_live = F.log_softmax(logits.double(), dim=1)
    mask = torch.zeros_like(log_live, dtype=torch.bool)
    mask[torch.arange(len(idx), device=idx.device), idx] = True
    log_live = log_live.masked_fill(mask, 0.)
    return (bank["probabilities"][idx] * (bank["log_probabilities"][idx] - log_live)).sum(1).mean()


def objective(value, target, target_keys, bank, idx, kl_weight):
    terms = {
        "coefficient_mse": F.mse_loss(value["coefficients"], target),
        "coefficient_correlation": .2 * (1 - base.rowcorr_t(value["coefficients"], target).mean()),
        "identity": 1 - F.cosine_similarity(value["query"], target_keys, dim=1).mean(),
        "donor_kl": donor_kl(value["logits"], bank, idx),
    }
    # The old matrix-proximity term is deliberately absent.
    total = terms["coefficient_mse"] + terms["coefficient_correlation"] + terms["identity"] + kl_weight * terms["donor_kl"]
    return total, terms


def compare_previous(context, out):
    report = Path("reports/learned_metric_20260927")
    for name in ("results.json", "model_manifest.json", "protocol.json", "runner_verification.json"):
        if base.sha(PREVIOUS / name) != base.sha(report / name):
            raise RuntimeError("Previous control receipt mismatch: " + name)
        shutil.copyfile(PREVIOUS / name, out / ("control_" + name))
    if base.sha(Path(metric.__file__)) != base.sha(PREVIOUS / "code/src/rico/experiments/direct_mil_learned_metric.py"):
        raise RuntimeError("Scorer implementation differs from the matched control")
    manifest = panel.read_json(PREVIOUS / "model_manifest.json")
    for name in ("inference_context.pt", "graph/graph_tensors.pt", "parent_student.pt", "readout_parameters.npz"):
        if base.sha(PREVIOUS / name) != manifest["files_sha256"][name]:
            raise RuntimeError("Previous control artifact drift: " + name)
    for name in ("graph/graph_tensors.pt", "parent_student.pt", "readout_parameters.npz"):
        if base.sha(out / name) != base.sha(PREVIOUS / name):
            raise RuntimeError("Control input differs: " + name)
    old = torch.load(PREVIOUS / "inference_context.pt", map_location="cpu", weights_only=True)
    def equal_tree(left, right):
        if isinstance(left, dict):
            if left.keys() != right.keys():
                raise RuntimeError("Context field mismatch")
            for key in left:
                equal_tree(left[key], right[key])
        elif not torch.equal(left.cpu(), right.cpu()):
            raise RuntimeError("Context tensor differs from matched control")
    equal_tree(context, old)
    base.write_json(out / "comparison_contract.json", {
        "previous_run": "36359872005", "previous_source_commit": "e749a10a1ca8b84d097a287603c3e2ce0074415b",
        "scorer_source_unchanged": True, "context_tensors_equal": True,
        "graph_parent_and_readout_hashes_equal": True,
        "changed": "Replace 0.1*relative matrix displacement squared with lambda*KL(frozen FIT donor distribution || live distribution)",
        "unchanged": "Initialization, rank8 scorer, seed, batches, LRs, original response and identity losses, parent inputs, readout and scoring population",
        "control_results_sha256": base.sha(out / "control_results.json"),
    })


def checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights, label, weight, epoch, records, rows):
    name = label + "_e" + str(epoch)
    path = out / "checkpoints" / (name + ".pt")
    torch.save({"state_dict": parent.cpu_tree(model.state_dict()), "arm": model.arm,
                "experiment_arm": label, "kl_weight": weight, "continued_epochs": epoch}, path)
    metrics, predictions = metric.evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
    row = {"config": name, "arm": label, "model_arm": model.arm, "kl_weight": weight,
           "continued_epochs": epoch, "student_epochs": 17 + (epoch if model.train_encoder else 0),
           "seed": SEED, "active_models": 1, "response_gain": metric.GAIN, "penalty": metric.PENALTY,
           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "hold_delta_vs_frozen": metrics["hold_PD"] - metric.CANONICAL_HOLD, **metrics}
    rows.append(row)
    records.append({"config": name, "path": str(path.relative_to(out)), "sha256": base.sha(path)})
    for split, values in predictions.items():
        np.savez_compressed(out / "predictions" / (name + "_" + split + ".npz"), **values)
    prior.emit("CHECKPOINT", row)
    return predictions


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
        "arms": ARMS, "epochs": EPOCHS, "seed": SEED,
        "reference": "Fixed frozen epoch17 student's FIT self-excluded donor probabilities; no gradients or refresh",
        "kl_direction": "KL(reference || learned)", "matrix_proximity_weight": 0.,
        "loss": "raw coefficient MSE+0.2*(1-coefficient correlation)+1-cos(q128,k128)+lambda*donor_KL",
        "optimizer": "Same as preceding panel: fresh AdamW encoder LR1e-4 WD1e-4; scorer LR1e-3 WD0; batch128 clip5",
        "metric": "Unchanged normalized192D shared projection; positive diagonal plus rank8 update; temperature learned",
        "selection": "HOLD development ranking; TUNE diagnostic; original freeze unchanged",
        "ensembles_permitted": False, "max_active_students": 1,
    })
    records, rows, errors, history, preflight = [], [], {}, [], {}
    frozen = metric.make_model(context, "frozen", initial).eval()
    bank = reference_bank(frozen, context, graph)
    torch.save(parent.cpu_tree(bank), out / "fit_kl_reference.pt")
    with torch.no_grad():
        baseline_weights = {s: frozen(context, graph, s, torch.arange(len(context["features"][s]), device=context["memory"].device))["weights"] for s in ("tune", "hold")}
    np.savez_compressed(out / "baseline_weights.npz", **{s: p.cpu().numpy() for s, p in baseline_weights.items()})
    original = checkpoint(out, frozen, context, graph, truth, shifts, decoder, baseline_weights, "frozen", 0., 0, records, rows)
    for split in ("tune", "hold"):
        with np.load(parent.PARENT / "selected" / (split + ".npz"), allow_pickle=False) as saved:
            for field in ("coefficients", "gene_delta"):
                metric.check(errors, "parent/" + split + "/" + field, original[split][field], saved[field], 2e-6)
    metric.check(errors, "parent/hold_score", rows[0]["hold_PD"], metric.CANONICAL_HOLD, 2e-6)
    idx = torch.arange(128, device=context["memory"].device)
    with torch.no_grad():
        ref_logits = frozen(context, graph, "fit", idx, exclude_self=True)["logits"]
        initial_kl = float(donor_kl(ref_logits, bank, idx))
    if abs(initial_kl) > 1e-10:
        raise RuntimeError("KL(reference,reference) is not zero")
    # Analytic check: d KL / d logits = (p_live - p_reference) / batch_size.
    leaf = ref_logits.detach().clone()
    leaf[:, -1] += .25
    leaf.requires_grad_(True)
    test_kl = donor_kl(leaf, bank, idx)
    actual = torch.autograd.grad(test_kl, leaf)[0]
    expected = ((F.softmax(leaf.double(), 1) - bank["probabilities"][idx]) / len(idx)).float()
    metric.check(errors, "kl/analytic_gradient", actual.detach().cpu().numpy(), expected.detach().cpu().numpy(), 1e-9)
    if float(test_kl.detach()) <= 0 or not torch.isfinite(actual).all() or torch.count_nonzero(actual[torch.arange(len(idx), device=idx.device), idx]):
        raise RuntimeError("Invalid perturbed KL or excluded-donor gradient")
    preflight["kl_reference_self"] = initial_kl
    preflight["kl_perturbed"] = float(test_kl.detach())
    preflight["reference_requires_grad"] = False
    preflight["reference_self_donor_weight"] = float(bank["probabilities"].diag().max())
    for model_arm in ("metric_only", "metric_joint"):
        model = metric.make_model(context, model_arm, initial).eval()
        _, init_predictions = metric.evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
        for split in ("tune", "hold"):
            metric.check(errors, "initial/" + model_arm + "/" + split, init_predictions[split]["coefficients"], original[split]["coefficients"], 2e-6)
        value = model(context, graph, "fit", idx, exclude_self=True)
        value["live_query"].retain_grad()
        value["live_keys"].retain_grad()
        loss, terms = objective(value, context["memory"][idx], context["keys"][idx], bank, idx, 1.)
        if abs(float(terms["donor_kl"].detach())) > 1e-8:
            raise RuntimeError("Metric initialization changed the reference distribution")
        loss.backward()
        paths = {"query_projection_output": metric.gradient_norm([value["live_query"]]),
                 "donor_projection_output": metric.gradient_norm([value["live_keys"]]),
                 "projection_diagonal": metric.gradient_norm([model.log_diagonal]),
                 "projection_left": metric.gradient_norm([model.left]),
                 "temperature": metric.gradient_norm([model.log_temperature_offset])}
        if model.train_encoder:
            paths["encoder"] = metric.gradient_norm(model.encoder.parameters())
        elif any(p.grad is not None for p in model.encoder.parameters()):
            raise RuntimeError("Frozen encoder got gradients")
        if torch.count_nonzero(value["weights"][torch.arange(len(idx), device=idx.device), idx]):
            raise RuntimeError("Self donation")
        preflight[model_arm] = {"gradient_norms": paths, "initial_kl": float(terms["donor_kl"].detach())}
        del model, value, loss
    base.write_json(out / "preflight.json", {"checks": preflight, "parity_errors": errors})
    del frozen, original
    for label, (model_arm, kl_weight) in ARMS.items():
        model = metric.make_model(context, model_arm, initial)
        groups = []
        if model.train_encoder:
            groups.append({"params": model.encoder.parameters(), "lr": .0001, "weight_decay": .0001})
        scorer = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("encoder.")]
        groups.append({"params": scorer, "lr": .001, "weight_decay": 0.})
        optimizer = torch.optim.AdamW(groups, fused=True)
        generator = torch.Generator(device=context["memory"].device).manual_seed(SEED + 29)
        for epoch in range(1, 9):
            model.train()
            order = torch.randperm(len(context["memory"]), generator=generator, device=context["memory"].device)
            sums = np.zeros(5, np.float64)
            count = 0
            for start in range(0, len(order), 128):
                idx = order[start:start + 128]
                value = model(context, graph, "fit", idx, exclude_self=True)
                loss, terms = objective(value, context["memory"][idx], context["keys"][idx], bank, idx, kl_weight)
                if not torch.isfinite(loss) or float(terms["donor_kl"].detach()) < -1e-10:
                    raise RuntimeError("Nonfinite loss or negative KL")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                sums += len(idx) * np.asarray([float(loss.detach())] + [float(t.detach()) for t in terms.values()])
                count += len(idx)
            history.append({"arm": label, "epoch": epoch, "kl_weight": kl_weight,
                **dict(zip(("total", "coefficient_mse", "coefficient_correlation", "identity", "donor_kl"), (sums / count).tolist(), strict=True))})
            if epoch in EPOCHS:
                checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights, label, kl_weight, epoch, records, rows)
                base.write_json(out / "progress.json", {"rows": rows, "history": history})
        if not model.train_encoder:
            for name, value in model.encoder.state_dict().items():
                if not torch.equal(value.cpu(), initial[name]):
                    raise RuntimeError("Frozen encoder changed")
        del model, optimizer
        torch.cuda.empty_cache()
    best = max(rows, key=lambda row: row["hold_PD"])
    record = next(r for r in records if r["config"] == best["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / record["path"], out / "selected/student.pt")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (best["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    required = ("inference_context.pt", "evaluation_arrays.npz", "baseline_weights.npz", "fit_kl_reference.pt",
                "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy", "shift_models.npz",
                "readout_parameters.npz", "parent_student.pt", "selected/student.pt", "control_results.json")
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": best,
        "frozen_baseline": rows[0], "canonical_hold_error": abs(rows[0]["hold_PD"] - metric.CANONICAL_HOLD),
        "best_per_arm": {arm: max((r for r in rows if r["arm"] == arm), key=lambda r: r["hold_PD"]) for arm in ARMS},
        "HOLD_used_for_selection": True, "selection_scope": "Single-seed bounded KL panel; original freeze unchanged"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "active_models": 1, "ensembles_permitted": False,
        "checkpoint_class": "rico.experiments.direct_mil_learned_metric.LearnedMetricStudent",
        "parent_freeze": str(parent.FREEZE), "parent_freeze_sha256": base.sha(parent.FREEZE),
        "status": "EXPERIMENTAL_KL_PANEL_WINNER; original go-forward unchanged"})
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"best": best})


def verify(out):
    # The inference architecture and checkpoint schema are unchanged.
    metric.verify(out)
    device = torch.device("cuda")
    context = torch.load(out / "inference_context.pt", map_location=device, weights_only=True)
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=device, weights_only=True)
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    model = metric.make_model(context, "frozen", initial)
    actual = reference_bank(model, context, graph)
    saved = torch.load(out / "fit_kl_reference.pt", map_location=device, weights_only=True)
    errors = {}
    for field in actual:
        metric.check(errors, "reference/" + field, actual[field].cpu().numpy(), saved[field].cpu().numpy(), 1e-12)
    result = panel.read_json(out / "runner_verification.json")
    result.update(kl_reference_verified=True, kl_reference_max_error=max(errors.values()))
    result["errors"].update(errors)
    result["max_error"] = max(result["max_error"], max(errors.values()))
    base.write_json(out / "runner_verification.json", result)
    prior.emit("KL_REFERENCE_VERIFIED", errors)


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
