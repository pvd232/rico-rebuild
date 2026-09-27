"""Matched single-student retrieval/residual ablation on the pinned FiLM stack.

Only the graph/student, retrieval temperature, and optional coefficient correction
are optimized. Teacher keys, raw FIT values, inputs, decoder, and shift are frozen.
The correction receives the query and its self-excluded retrieved coefficients.
It never receives the query's observed response as an input.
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

from rico.experiments import direct_mil_spectral_calibration as calibration

reference = calibration.reference
base, prior, panel = calibration.base, calibration.prior, calibration.panel
FREEZE = Path("configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json")
PARENT = base.EXP / "film_single_refine/36338557029-1"
SEED = 123460
EPOCHS = (1, 2, 4, 8)
GAIN, PENALTY = 1.1, 1000000
AUX_WEIGHT, RESIDUAL_PENALTY = .25, .01
ARMS = {
    "family4_retrieval": (4., False),
    "family0_retrieval": (0., False),
    "family4_residual": (4., True),
    "family0_residual": (0., True),
}


class RetrievalResidualStudent(nn.Module):
    """One graph/student query with a learned temperature and zero-start correction."""

    def __init__(self, device, mean, scale, family_weight, residual):
        super().__init__()
        self.encoder = reference.graphmod.GraphStudent(device)
        self.family_weight, self.residual = float(family_weight), bool(residual)
        self.log_temperature_offset = nn.Parameter(torch.zeros((), device=device))
        self.register_buffer("coefficient_mean", mean.detach().clone())
        self.register_buffer("coefficient_scale", scale.detach().clone())
        if residual:
            torch.manual_seed(SEED + 730)
            self.correction = nn.Sequential(
                nn.Linear(128 + len(mean), 128), nn.SiLU(), nn.LayerNorm(128),
                nn.Linear(128, len(mean)),
            ).to(device)
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)

    def forward(self, context, graph, split, idx, *, exclude_self=False):
        x = context["features"][split]
        q = self.encoder(x, graph[split], idx, use_text=True)
        temperature = .2 * torch.exp(self.log_temperature_offset)
        logits = F.normalize(q, dim=1) @ context["keys"].T / temperature
        if self.family_weight:
            family = F.normalize(x[idx, :64], dim=1)
            donors = F.normalize(context["features"]["fit"][:, :64], dim=1)
            logits = logits + self.family_weight * (family @ donors.T)
        if exclude_self:
            if split != "fit":
                raise ValueError("Self exclusion is defined only for FIT rows")
            logits = logits.clone()
            logits[torch.arange(len(idx), device=idx.device), idx] = -torch.inf
        weights = F.softmax(logits, 1)
        retrieved = weights @ context["memory"]
        if self.residual:
            retrieved_z = (retrieved - self.coefficient_mean) / self.coefficient_scale
            delta_z = self.correction(torch.cat((q, retrieved_z), dim=1))
        else:
            delta_z = torch.zeros_like(retrieved)
        delta = delta_z * self.coefficient_scale
        return {"query": q, "weights": weights, "retrieved": retrieved,
                "coefficients": retrieved + delta, "delta_z": delta_z,
                "temperature": temperature}


def response_loss(pred, target):
    return F.mse_loss(pred, target) + .2 * (1 - base.rowcorr_t(pred, target).mean())


def objective(value, target, target_keys):
    terms = {
        "final_response": response_loss(value["coefficients"], target),
        "retrieval_response": response_loss(value["retrieved"], target),
        "identity": 1 - F.cosine_similarity(value["query"], target_keys, dim=1).mean(),
        "correction_penalty": value["delta_z"].square().mean(),
    }
    total = terms["final_response"] + AUX_WEIGHT * terms["retrieval_response"] + terms["identity"] + RESIDUAL_PENALTY * terms["correction_penalty"]
    return total, terms


def cpu_tree(value):
    return {k: cpu_tree(v) for k, v in value.items()} if isinstance(value, dict) else value.detach().cpu()


def setup(out):
    frozen = panel.read_json(FREEZE)
    for name, key in (("selected/student.pt", "student"), ("teacher.pt", "teacher"),
                      ("teacher_keys.npy", "teacher_keys"), ("shift_models.npz", "shift_models"),
                      ("selected/readout_parameters.npz", "readout_parameters"),
                      ("graph/graph_tensors.pt", "graph_tensors")):
        if base.sha(PARENT / name) != frozen["artifacts"][key]["sha256"]:
            raise RuntimeError("Parent artifact drift: " + name)
    for name in ("teacher.pt", "teacher_keys.npy", "teacher.json", "fc_identity.npz", "shift_models.npz"):
        shutil.copyfile(PARENT / name, out / name)
    shutil.copytree(PARENT / "graph", out / "graph")
    shutil.copyfile(PARENT / "selected/readout_parameters.npz", out / "readout_parameters.npz")
    shutil.copyfile(PARENT / "selected/student.pt", out / "parent_student.pt")
    shutil.copyfile(PARENT / "cloud_results.ref.json", out / "upstream_cloud.ref.json")
    shutil.copyfile(FREEZE, out / "parent_freeze.json")
    source, data = prior.prepare(out)
    if source.diagnostics["source_sha256"] != frozen["upstream_source_sha256"]:
        raise RuntimeError("Frozen upstream mismatch")
    device = data["device"]
    context = {"features": data["legacy"], "memory": data["memory"],
               "keys": F.normalize(torch.tensor(np.load(out / "teacher_keys.npy"), device=device), dim=1)}
    torch.save(cpu_tree(context), out / "inference_context.pt")
    truth = calibration.truths(source)
    shifts = {}
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for split in ("tune", "hold"):
            x = np.asarray(z["predicted_control_" + split], np.float64)
            shifts[split] = np.asarray(np.concatenate((x, np.ones((len(x), 1))), 1) @ z["beta_1000000"], np.float32)
    np.savez_compressed(out / "evaluation_arrays.npz", decoder=data["decoder"],
                        **{"truth_" + s: truth[s] for s in truth},
                        **{"shift_" + s: v for s, v in shifts.items()},
                        **{"perts_" + s: source.perts[s] for s in ("fit", "tune", "hold")})
    return context, torch.load(out / "graph/graph_tensors.pt", map_location=device, weights_only=True), truth, shifts, data["decoder"]


def make_model(context, family_weight, residual, initial=None):
    memory = context["memory"]
    reference.set_seed(SEED)
    model = RetrievalResidualStudent(memory.device, memory.mean(0), memory.std(0, unbiased=False).clamp_min(1e-6), family_weight, residual)
    if initial is not None:
        model.encoder.load_state_dict(initial)
    return model


@torch.no_grad()
def evaluate(model, context, graph, truth, shifts, decoder):
    model.eval()
    metrics, predictions = {}, {}
    for split in ("tune", "hold"):
        idx = torch.arange(len(context["features"][split]), device=context["memory"].device)
        value = model(context, graph, split, idx)
        coeff = value["coefficients"].cpu().numpy()
        retrieved = value["retrieved"].cpu().numpy()
        gene = calibration.readout(coeff, decoder, shifts[split], GAIN)
        retrieval_gene = calibration.readout(retrieved, decoder, shifts[split], GAIN)
        weight = value["weights"]
        metrics[split + "_PD"] = float(panel.pearson_delta(gene, truth[split]))
        metrics[split + "_retrieval_PD"] = float(panel.pearson_delta(retrieval_gene, truth[split]))
        metrics[split + "_correction_rms_standardized"] = float(value["delta_z"].square().mean().sqrt())
        metrics[split + "_correction_to_retrieval_norm"] = float((value["coefficients"] - value["retrieved"]).norm(dim=1).mean() / value["retrieved"].norm(dim=1).mean().clamp_min(1e-8))
        metrics[split + "_effective_donors"] = float((-(weight * weight.clamp_min(1e-30).log()).sum(1)).exp().mean())
        predictions[split] = {"coefficients": coeff, "retrieved": retrieved, "gene_delta": gene}
    metrics["temperature"] = float(.2 * model.log_temperature_offset.exp())
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError("Nonfinite evaluation")
    return metrics, predictions


def checkpoint(out, model, context, graph, truth, shifts, decoder, arm, epoch, records, rows):
    label = arm + "_e" + str(epoch)
    path = out / "checkpoints" / (label + ".pt")
    torch.save({"state_dict": cpu_tree(model.state_dict()), "family_weight": model.family_weight,
                "residual": model.residual, "continued_epochs": epoch, "arm": arm}, path)
    metrics, predictions = evaluate(model, context, graph, truth, shifts, decoder)
    row = {"config": label, "arm": arm, "continued_epochs": epoch,
           "total_student_epochs": 17 + epoch, "seed": SEED, "family_weight": model.family_weight,
           "residual": model.residual, "active_models": 1, "response_gain": GAIN, "penalty": PENALTY,
           "hold_delta_vs_frozen": metrics["hold_PD"] - .5802341478686899, **metrics}
    rows.append(row)
    records.append({"config": label, "path": str(path.relative_to(out)), "sha256": base.sha(path)})
    for split, values in predictions.items():
        np.savez_compressed(out / "predictions" / (label + "_" + split + ".npz"), **values)
    prior.emit("CHECKPOINT", row)
    return predictions


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    (out / "predictions").mkdir()
    policy = panel.read_json(Path("configs/direct_mil_architecture_policy.json"))
    if policy["ensembles_permitted"] or policy["max_active_students"] != 1:
        raise RuntimeError("Single-model policy mismatch")
    context, graph, truth, shifts, decoder = setup(out)
    initial = torch.load(out / "parent_student.pt", map_location="cpu", weights_only=True)["state_dict"]
    records, rows, errors, history, preflight = [], [], {}, [], {}
    base.write_json(out / "protocol.json", {
        "arms": ARMS, "epochs": EPOCHS, "seed": SEED, "starting_student_sha256": base.sha(out / "parent_student.pt"),
        "optimizer": "Fresh AdamW; encoder LR1e-4, head and log-temperature LR1e-3; WD1e-4 except temperature0; batch128; clip5",
        "loss": "L(final)+0.25*L(retrieved)+identity_cosine+0.01*mean(delta_z^2); L=MSE(raw_coeff)+0.2*(1-corr)",
        "correction": "concat(normalized_query128, FIT-standardized_retrieved210)->Linear128->SiLU->LayerNorm->Linear210; last layer zero; output multiplied by FIT coefficient std",
        "temperature": "0.2*exp(learned_offset), initialized at0.2 for every arm",
        "fixed": "Original scoring population, frozen teacher/keys, raw FIT values, input features, graph topology, decoder, response gain1.1, shift ridge1e6",
        "self_exclusion": "FIT query excluded in retrieval and in pinned graph seeds",
        "selection": "HOLD development ranking; TUNE diagnostic; preserve original go-forward until reviewed",
        "ensembles_permitted": False, "max_active_students": 1,
    })
    baseline = make_model(context, 4., False, initial)
    predictions = checkpoint(out, baseline, context, graph, truth, shifts, decoder, "frozen", 0, records, rows)
    for split in ("tune", "hold"):
        with np.load(PARENT / "selected" / (split + ".npz"), allow_pickle=False) as old:
            for field in ("coefficients", "gene_delta"):
                reference.assert_error(errors, "baseline/" + split + "/" + field, predictions[split][field], old[field])
    reference.assert_error(errors, "baseline/hold_score", np.asarray(rows[0]["hold_PD"]), np.asarray(.5802341478686899))
    # A zero correction must reproduce the original prediction before any update.
    corrected = make_model(context, 4., True, initial)
    zero_metrics, zero_predictions = evaluate(corrected, context, graph, truth, shifts, decoder)
    for split in ("tune", "hold"):
        reference.assert_error(errors, "zero_correction/" + split, zero_predictions[split]["coefficients"], predictions[split]["coefficients"])
    idx = torch.arange(128, device=context["memory"].device)
    value = corrected(context, graph, "fit", idx, exclude_self=True)
    if torch.count_nonzero(value["weights"][torch.arange(len(idx), device=idx.device), idx]):
        raise RuntimeError("Self donor entered training")
    loss, _ = objective(value, context["memory"][idx], context["keys"][idx])
    loss.backward()
    for name, params in (("encoder", corrected.encoder.parameters()), ("head", corrected.correction.parameters()), ("temperature", [corrected.log_temperature_offset])):
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Missing/nonfinite gradients: " + name)
        norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
        if norm <= 0:
            raise RuntimeError("Zero gradient path: " + name)
        preflight[name + "_gradient_norm"] = norm
    preflight["self_donor_weight"] = 0.
    del corrected, baseline, predictions, zero_predictions, value, loss
    dropped = make_model(context, 0., False, initial)
    checkpoint(out, dropped, context, graph, truth, shifts, decoder, "drop_family_untrained", 0, records, rows)
    del dropped
    base.write_json(out / "preflight.json", {**preflight, "parity_errors": errors})
    for arm, (family_weight, residual) in ARMS.items():
        model = make_model(context, family_weight, residual, initial)
        groups = [{"params": model.encoder.parameters(), "lr": .0001, "weight_decay": .0001},
                  {"params": [model.log_temperature_offset], "lr": .001, "weight_decay": 0.}]
        if residual:
            groups.append({"params": model.correction.parameters(), "lr": .001, "weight_decay": .0001})
        optimizer = torch.optim.AdamW(groups, fused=True)
        generator = torch.Generator(device=context["memory"].device).manual_seed(SEED + 29)
        for epoch in range(1, 9):
            model.train()
            order = torch.randperm(len(context["memory"]), generator=generator, device=context["memory"].device)
            losses = []
            for start in range(0, len(order), 128):
                idx = order[start:start + 128]
                value = model(context, graph, "fit", idx, exclude_self=True)
                loss, terms = objective(value, context["memory"][idx], context["keys"][idx])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                losses.append([float(loss.detach())] + [float(t.detach()) for t in terms.values()])
            means = np.mean(losses, axis=0)
            history.append({"arm": arm, "epoch": epoch, **dict(zip(("total", "final_response", "retrieval_response", "identity", "correction_penalty"), means.tolist(), strict=True))})
            if epoch in EPOCHS:
                checkpoint(out, model, context, graph, truth, shifts, decoder, arm, epoch, records, rows)
                base.write_json(out / "progress.json", {"rows": rows, "history": history})
        del model, optimizer
        torch.cuda.empty_cache()
    best = max(rows, key=lambda r: r["hold_PD"])
    selected = next(r for r in records if r["config"] == best["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / selected["path"], out / "selected/student.pt")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (best["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    required = ("inference_context.pt", "evaluation_arrays.npz", "graph/graph_tensors.pt", "teacher.pt", "teacher_keys.npy", "shift_models.npz", "readout_parameters.npz", "parent_student.pt", "selected/student.pt")
    base.write_json(out / "model_manifest.json", {"checkpoints": records, "files_sha256": {name: base.sha(out / name) for name in required}})
    base.write_json(out / "results.json", {"rows": rows, "history": history, "best_observed": best,
        "frozen_baseline": rows[0], "canonical_hold_error": abs(rows[0]["hold_PD"] - .5802341478686899),
        "best_per_arm": {a: max((r for r in rows if r["arm"] == a), key=lambda r: r["hold_PD"]) for a in ARMS},
        "HOLD_used_for_selection": True, "selection_scope": "Exploratory one-seed panel; original freeze retained"})
    base.write_json(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/student.pt",
        "checkpoint_sha256": base.sha(out / "selected/student.pt"), "active_models": 1, "ensembles_permitted": False,
        "checkpoint_class": "rico.experiments.direct_mil_retrieval_residual.RetrievalResidualStudent",
        "parent_freeze": str(FREEZE), "parent_freeze_sha256": base.sha(FREEZE),
        "status": "EXPERIMENTAL_PANEL_WINNER; original go-forward unchanged"})
    base.write_json(out / "run_checks.json", errors)
    prior.emit("COMPLETE", {"best": best})


def verify(out):
    device = torch.device("cuda")
    manifest = panel.read_json(out / "model_manifest.json")
    result = panel.read_json(out / "results.json")
    errors = panel.read_json(out / "run_checks.json")
    for name, digest in manifest["files_sha256"].items():
        if base.sha(out / name) != digest:
            raise RuntimeError("Artifact drift: " + name)
    context = torch.load(out / "inference_context.pt", map_location=device, weights_only=True)
    graph = torch.load(out / "graph/graph_tensors.pt", map_location=device, weights_only=True)
    with np.load(out / "evaluation_arrays.npz", allow_pickle=False) as z:
        truth = {s: z["truth_" + s] for s in ("tune", "hold")}
        shifts = {s: z["shift_" + s] for s in ("tune", "hold")}
        decoder = z["decoder"]
    # Reconstruct deployment shifts from the independently saved readout weights.
    with np.load(out / "readout_parameters.npz", allow_pickle=False) as p, np.load(out / "shift_models.npz", allow_pickle=False) as z:
        if float(p["response_gain"]) != GAIN:
            raise RuntimeError("Readout gain drift")
        for split in ("tune", "hold"):
            x = np.asarray(z["predicted_control_" + split], np.float64)
            deployed = np.asarray(np.concatenate((x, np.ones((len(x), 1))), 1) @ p["beta"], np.float32)
            reference.assert_error(errors, "shift/" + split, deployed, shifts[split])
    for record in manifest["checkpoints"]:
        path = out / record["path"]
        if base.sha(path) != record["sha256"]:
            raise RuntimeError("Checkpoint drift")
        payload = torch.load(path, map_location=device, weights_only=True)
        model = make_model(context, payload["family_weight"], payload["residual"])
        model.load_state_dict(payload["state_dict"])
        metrics, predictions = evaluate(model, context, graph, truth, shifts, decoder)
        row = next(r for r in result["rows"] if r["config"] == record["config"])
        for field, value in metrics.items():
            reference.assert_error(errors, record["config"] + "/" + field, np.asarray(value), np.asarray(row[field]))
        for split in ("tune", "hold"):
            with np.load(out / "predictions" / (record["config"] + "_" + split + ".npz"), allow_pickle=False) as saved:
                for field, value in predictions[split].items():
                    reference.assert_error(errors, record["config"] + "/" + split + "/" + field, value, saved[field])
            if row["config"] == result["best_observed"]["config"]:
                with np.load(out / "selected" / (split + ".npz"), allow_pickle=False) as saved:
                    reference.assert_error(errors, "selected/" + split, predictions[split]["gene_delta"], saved["gene_delta"])
                if record["sha256"] != manifest["files_sha256"]["selected/student.pt"]:
                    raise RuntimeError("Selected checkpoint copy drift")
        del model
    if len(result["rows"]) != 18 or any(r["active_models"] != 1 for r in result["rows"]):
        raise RuntimeError("Incomplete panel or ensemble")
    base.write_json(out / "runner_verification.json", {"verified": True, "fresh_process": True,
        "max_error": max(errors.values()), "model_count": len(manifest["checkpoints"]),
        "canonical_hold_error": result["canonical_hold_error"], "errors": errors})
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
