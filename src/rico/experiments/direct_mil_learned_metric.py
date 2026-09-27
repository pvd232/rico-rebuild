"""Learn retrieval geometry on both sides of the frozen single-student model.

The response teacher and donor values stay frozen. Metric arms transform query
and donor descriptors through the same live projection; both paths get gradients.
Every arm starts at the original scorer. No response correction or ensemble.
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
import torch.nn.functional as F

from rico.experiments import direct_mil_retrieval_residual as parent

base, prior, panel, reference = parent.base, parent.prior, parent.panel, parent.reference
SEED, EPOCHS = parent.SEED, parent.EPOCHS
GAIN, PENALTY = parent.GAIN, parent.PENALTY
ARMS = ("scales_only", "metric_only", "metric_joint", "student_control")
RANK, PROXIMAL_WEIGHT = 8, .1
CANONICAL_HOLD = .5802341478686899


class LearnedMetricStudent(nn.Module):
    """One student and one scorer, with a shared 192D metric when requested."""

    def __init__(self, device, arm):
        super().__init__()
        if arm not in (*ARMS, "frozen"):
            raise ValueError(arm)
        self.arm = arm
        self.train_encoder = arm in ("metric_joint", "student_control")
        self.is_metric = arm in ("metric_only", "metric_joint")
        self.encoder = reference.graphmod.GraphStudent(device)
        self.encoder.requires_grad_(self.train_encoder)
        if arm == "scales_only":
            self.log_scales = nn.Parameter(torch.zeros(2, device=device))
        if self.is_metric:
            diagonal = torch.cat((torch.full((128,), math.sqrt(5.)), torch.full((64,), 2.))).to(device)
            self.register_buffer("initial_diagonal", diagonal)
            self.log_diagonal = nn.Parameter(torch.zeros(192, device=device))
            self.left = nn.Parameter(torch.zeros(192, RANK, device=device))
            generator = torch.Generator().manual_seed(SEED + 901)
            self.right = nn.Parameter((torch.randn(192, RANK, generator=generator) / math.sqrt(192)).to(device))
            self.log_temperature_offset = nn.Parameter(torch.zeros((), device=device))

    def train(self, mode=True):
        super().train(mode)
        if not self.train_encoder:
            self.encoder.eval()
        return self

    def projection(self):
        # Full-rank initial geometry, with coordinate rescaling and rank-8 mixing.
        return (torch.diag(self.log_diagonal.exp()) + self.left @ self.right.T) * self.initial_diagonal[None, :]

    def proximity(self):
        if not self.is_metric:
            return next(self.parameters()).new_zeros(())
        return (self.projection() - torch.diag(self.initial_diagonal)).square().sum() / self.initial_diagonal.square().sum()

    def forward(self, context, graph, split, idx, *, exclude_self=False):
        x = context["features"][split]
        if self.train_encoder:
            q = self.encoder(x, graph[split], idx, use_text=True)
        else:
            with torch.no_grad():
                q = self.encoder(x, graph[split], idx, use_text=True)
        q = F.normalize(q, dim=1)
        family = F.normalize(x[idx, :64], dim=1)
        donors = F.normalize(context["features"]["fit"][:, :64], dim=1)
        keys = context["keys"]
        live_query, live_keys = q, keys
        if self.is_metric:
            w = self.projection()
            live_query = F.normalize(F.linear(torch.cat((q, family), 1), w), dim=1)
            # Do not detach: the donor-side projection must receive gradients.
            live_keys = F.normalize(F.linear(torch.cat((keys, donors), 1), w), dim=1)
            temperature = self.log_temperature_offset.exp() / 9.
            logits = (live_query @ live_keys.T) / temperature
        elif self.arm == "scales_only":
            scales = self.log_scales.exp() * q.new_tensor([5., 4.])
            logits = scales[0] * (q @ keys.T) + scales[1] * (family @ donors.T)
        else:
            logits = (q @ keys.T) / .2 + 4. * (family @ donors.T)
        if exclude_self:
            if split != "fit":
                raise ValueError("FIT self-exclusion only")
            logits = logits.clone()
            logits[torch.arange(len(idx), device=idx.device), idx] = -torch.inf
        weights = F.softmax(logits, dim=1)
        return {"query": q, "live_query": live_query, "live_keys": live_keys,
                "logits": logits, "weights": weights, "coefficients": weights @ context["memory"]}


def make_model(context, arm, initial=None):
    reference.set_seed(SEED)
    model = LearnedMetricStudent(context["memory"].device, arm)
    if initial is not None:
        model.encoder.load_state_dict(initial)
    return model


def objective(model, value, target, target_keys):
    terms = {
        "coefficient_mse": F.mse_loss(value["coefficients"], target),
        "coefficient_correlation": .2 * (1 - base.rowcorr_t(value["coefficients"], target).mean()),
        "identity": 1 - F.cosine_similarity(value["query"], target_keys, dim=1).mean(),
        "metric_proximity": PROXIMAL_WEIGHT * model.proximity(),
    }
    return sum(terms.values()), terms


def check(errors, name, actual, expected, tolerance=1e-6):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    errors[name] = error
    if not math.isfinite(error) or error > tolerance:
        raise RuntimeError(f"{name}: {error} exceeds {tolerance}")


@torch.no_grad()
def evaluate(model, context, graph, truth, shifts, decoder, baseline_weights):
    model.eval()
    metrics, predictions = {}, {}
    for split in ("tune", "hold"):
        idx = torch.arange(len(context["features"][split]), device=context["memory"].device)
        value = model(context, graph, split, idx)
        coeff = value["coefficients"].cpu().numpy()
        gene = parent.calibration.readout(coeff, decoder, shifts[split], GAIN)
        weights = value["weights"]
        previous = baseline_weights[split]
        top = weights.topk(10, 1).indices
        old_top = previous.topk(10, 1).indices
        metrics[split + "_PD"] = float(panel.pearson_delta(gene, truth[split]))
        metrics[split + "_effective_donors"] = float((-(weights * weights.clamp_min(1e-30).log()).sum(1)).exp().mean())
        metrics[split + "_top10_overlap"] = float((top[:, :, None] == old_top[:, None, :]).any(2).float().mean())
        metrics[split + "_weight_total_variation"] = float(.5 * (weights - previous).abs().sum(1).mean())
        metrics[split + "_kl_from_frozen"] = float((previous * (previous.clamp_min(1e-30).log() - weights.clamp_min(1e-30).log())).sum(1).mean())
        predictions[split] = {"coefficients": coeff, "gene_delta": gene, "weights": weights.cpu().numpy(), "query": value["query"].cpu().numpy()}
    if model.is_metric:
        w = model.projection()
        metrics["temperature"] = float(model.log_temperature_offset.exp() / 9.)
        metrics["projection_relative_change"] = float(model.proximity().sqrt())
        metrics["response_input_column_rms"] = float(w[:, :128].square().sum(0).mean().sqrt())
        metrics["family_input_column_rms"] = float(w[:, 128:].square().sum(0).mean().sqrt())
        metrics["cross_block_relative_norm"] = float((w[:128, 128:].square().sum() + w[128:, :128].square().sum()).sqrt() / model.initial_diagonal.norm())
    else:
        scales = (model.log_scales.exp() * context["memory"].new_tensor([5., 4.])) if model.arm == "scales_only" else context["memory"].new_tensor([5., 4.])
        metrics.update(response_score_scale=float(scales[0]), family_score_scale=float(scales[1]))
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError("Nonfinite evaluation")
    return metrics, predictions


def checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights, epoch, records, rows):
    label = model.arm + "_e" + str(epoch)
    path = out / "checkpoints" / (label + ".pt")
    torch.save({"state_dict": parent.cpu_tree(model.state_dict()), "arm": model.arm, "continued_epochs": epoch}, path)
    metrics, predictions = evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
    row = {"config": label, "arm": model.arm, "continued_epochs": epoch, "seed": SEED,
           "student_epochs": 17 + (epoch if model.train_encoder else 0), "active_models": 1,
           "response_gain": GAIN, "penalty": PENALTY, "hold_delta_vs_frozen": metrics["hold_PD"] - CANONICAL_HOLD,
           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), **metrics}
    rows.append(row)
    records.append({"config": label, "path": str(path.relative_to(out)), "sha256": base.sha(path)})
    for split, values in predictions.items():
        np.savez_compressed(out / "predictions" / (label + "_" + split + ".npz"), **values)
    prior.emit("CHECKPOINT", row)
    return predictions


def gradient_norm(params):
    grads = [p.grad for p in params if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError("Missing or nonfinite gradient")
    norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
    if norm <= 0:
        raise RuntimeError("Zero gradient path")
    return norm


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    (out / "predictions").mkdir()
    policy = panel.read_json(Path("configs/direct_mil_architecture_policy.json"))
    if policy["ensembles_permitted"] or policy["max_active_students"] != 1:
        raise RuntimeError("Single-model policy mismatch")
    context, graph, truth, shifts, decoder = parent.setup(out)
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    base.write_json(out / "protocol.json", {
        "arms": ARMS, "epochs": EPOCHS, "seed": SEED, "rank": RANK,
        "initial_projection": "diag(sqrt(5)*I128,2*I64); temperature1/9",
        "projection": "W=(diag(exp(d))+U@V.T)@W0; d=0,U=0,V seeded N(0,1/192); d,U,V trainable",
        "optimizer": "Fresh AdamW; encoder LR1e-4 WD1e-4; all scorer parameters LR1e-3 WD0; batch128 clip5",
        "loss": "raw coefficient MSE +0.2*(1-corr)+1-cos(q128,k128)+0.1*||W-W0||F^2/||W0||F^2",
        "identity": "Original 128D query/key coordinates, not transformed 192D retrieval coordinates",
        "fixed": "Teacher and raw keys; raw FIT donor values; descriptors; graph topology; decoder; controls; gain1.1 ridge1e6; scoring population",
        "donor_gradients": "Both query and donor pass through the same live W; no detach of transformed donor keys",
        "self_exclusion": "FIT query masked in retrieval; pinned graph query exclusion inherited",
        "selection": "HOLD development ranking; TUNE diagnostic; original pointer remains unchanged",
        "ensembles_permitted": False, "max_active_students": 1,
    })
    records, rows, errors, history, preflight = [], [], {}, [], {}
    baseline = make_model(context, "frozen", initial).eval()
    with torch.no_grad():
        baseline_weights = {s: baseline(context, graph, s, torch.arange(len(context["features"][s]), device=context["memory"].device))["weights"] for s in ("tune", "hold")}
    np.savez_compressed(out / "baseline_weights.npz", **{s: w.cpu().numpy() for s, w in baseline_weights.items()})
    predictions = checkpoint(out, baseline, context, graph, truth, shifts, decoder, baseline_weights, 0, records, rows)
    for split in ("tune", "hold"):
        with np.load(parent.PARENT / "selected" / (split + ".npz"), allow_pickle=False) as old:
            for field in ("coefficients", "gene_delta"):
                check(errors, "parent/" + split + "/" + field, predictions[split][field], old[field], 2e-6)
    check(errors, "parent/hold_score", rows[0]["hold_PD"], CANONICAL_HOLD, 2e-6)
    idx = torch.arange(128, device=context["memory"].device)
    with torch.no_grad():
        original_fit_logits = baseline(context, graph, "fit", idx)["logits"].cpu().numpy()
    for arm in ARMS:
        model = make_model(context, arm, initial).eval()
        init_metrics, init_predictions = evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
        for split in ("tune", "hold"):
            for field in ("coefficients", "gene_delta", "weights"):
                check(errors, "initial/" + arm + "/" + split + "/" + field, init_predictions[split][field], predictions[split][field], 2e-6)
        value = model(context, graph, "fit", idx)
        check(errors, "initial/" + arm + "/logits", value["logits"].detach().cpu().numpy(), original_fit_logits, 1e-5)
        value = model(context, graph, "fit", idx, exclude_self=True)
        if torch.count_nonzero(value["weights"][torch.arange(len(idx), device=idx.device), idx]):
            raise RuntimeError("Nonzero self donation")
        if model.is_metric:
            value["live_query"].retain_grad()
            value["live_keys"].retain_grad()
        loss, _ = objective(model, value, context["memory"][idx], context["keys"][idx])
        loss.backward()
        paths = {}
        if model.train_encoder:
            paths["encoder"] = gradient_norm(model.encoder.parameters())
        elif any(p.grad is not None for p in model.encoder.parameters()):
            raise RuntimeError("Frozen encoder received gradients")
        if arm == "scales_only":
            paths["score_scales"] = gradient_norm([model.log_scales])
        if model.is_metric:
            paths["projection_diagonal"] = gradient_norm([model.log_diagonal])
            paths["projection_left"] = gradient_norm([model.left])
            paths["temperature"] = gradient_norm([model.log_temperature_offset])
            paths["query_projection_output"] = gradient_norm([value["live_query"]])
            paths["donor_projection_output"] = gradient_norm([value["live_keys"]])
        preflight[arm] = {"gradient_norms": paths, "self_donor_weight": 0., "initial_hold": init_metrics["hold_PD"]}
        del model, value, loss
    base.write_json(out / "preflight.json", {"checks": preflight, "parity_errors": errors})
    del baseline, predictions
    for arm in ARMS:
        model = make_model(context, arm, initial)
        groups = []
        if model.train_encoder:
            groups.append({"params": model.encoder.parameters(), "lr": .0001, "weight_decay": .0001})
        scorer = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        if scorer:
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
                loss, terms = objective(model, value, context["memory"][idx], context["keys"][idx])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                sums += len(idx) * np.asarray([float(loss.detach())] + [float(t.detach()) for t in terms.values()])
                count += len(idx)
            history.append({"arm": arm, "epoch": epoch, **dict(zip(("total", "coefficient_mse", "coefficient_correlation", "identity", "metric_proximity"), (sums / count).tolist(), strict=True))})
            if epoch in EPOCHS:
                checkpoint(out, model, context, graph, truth, shifts, decoder, baseline_weights, epoch, records, rows)
                base.write_json(out / "progress.json", {"rows": rows, "history": history})
        if not model.train_encoder:
            for name, value in model.encoder.state_dict().items():
                if not torch.equal(value.cpu(), initial[name]):
                    raise RuntimeError("Frozen encoder changed: " + name)
        del model, optimizer
        torch.cuda.empty_cache()
    best = max(rows, key=lambda r: r["hold_PD"])
    selected = next(r for r in records if r["config"] == best["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / selected["path"], out / "selected/student.pt")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (best["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    required = ("inference_context.pt", "evaluation_arrays.npz", "baseline_weights.npz", "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy", "shift_models.npz", "readout_parameters.npz", "parent_student.pt", "selected/student.pt")
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": best,
        "frozen_baseline": rows[0], "canonical_hold_error": abs(rows[0]["hold_PD"] - CANONICAL_HOLD),
        "best_per_arm": {a: max((r for r in rows if r["arm"] == a), key=lambda r: r["hold_PD"]) for a in ARMS},
        "HOLD_used_for_selection": True, "selection_scope": "Exploratory single-seed panel; frozen pointer unchanged"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "active_models": 1, "ensembles_permitted": False,
        "checkpoint_class": "rico.experiments.direct_mil_learned_metric.LearnedMetricStudent",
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
            check(errors, "shift/" + split, deployed, shifts[split])
    for record in manifest["checkpoints"]:
        path = out / record["path"]
        if base.sha(path) != record["sha256"]:
            raise RuntimeError("Checkpoint drift")
        payload = torch.load(path, map_location=device, weights_only=True)
        model = make_model(context, payload["arm"])
        model.load_state_dict(payload["state_dict"])
        metrics, predictions = evaluate(model, context, graph, truth, shifts, decoder, baseline_weights)
        row = next(r for r in result["rows"] if r["config"] == record["config"])
        for field, value in metrics.items():
            check(errors, record["config"] + "/" + field, value, row[field])
        for split in ("tune", "hold"):
            with np.load(out / "predictions" / (record["config"] + "_" + split + ".npz"), allow_pickle=False) as saved:
                for field, value in predictions[split].items():
                    check(errors, record["config"] + "/" + split + "/" + field, value, saved[field])
            if row["config"] == result["best_observed"]["config"]:
                with np.load(out / "selected" / (split + ".npz"), allow_pickle=False) as saved:
                    check(errors, "selected/" + split, predictions[split]["gene_delta"], saved["gene_delta"])
                if record["sha256"] != manifest["files_sha256"]["selected/student.pt"]:
                    raise RuntimeError("Selected checkpoint drift")
        del model
    if len(result["rows"]) != 17 or any(r["active_models"] != 1 for r in result["rows"]):
        raise RuntimeError("Incomplete panel or ensemble")
    base.write_json(out / "runner_verification.json", {"verified": True, "fresh_process": True,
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
    reference.set_seed(SEED)
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
