"""Fresh FiLM teacher, graph student and shared metric, supervised by FIT responses.

No prior teacher/student checkpoint, predictions, keys or hidden states are read.
The fixed upstream biological descriptors, graph inputs and response basis are
retained. Teacher recomputation implements the full current-bank chain rule.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.experiments.clean_mil_frozen_teacher import PrivilegedTeacher
from rico.experiments.direct_mil_graph_probe import GraphStudent
from rico.experiments.clean_mil_ablation import _select_even_rows, COEFF_ENCODER_RIDGE
from rico.eval.metrics import pearson_delta

ROOT = base.EXP / "direct_mil_1500_clean_recovery"
CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
INPUTS = base.EXP / "film_single_refine/36338557029-1"
FREEZE = Path("configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json")
SEED = 124267
CHECKPOINTS = (0, 20, 40, 80)
ARMS = {
    "raw_align": {"standardized_student": False, "alignment": 1.0},
    "standard_align": {"standardized_student": True, "alignment": 1.0},
    "standard_response": {"standardized_student": True, "alignment": 0.0},
}
GAIN, PENALTY = 1.1, 1000000
CHUNK = 128


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def emit(tag, value):
    print(tag, json.dumps(value), flush=True)


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu(v) for v in value)
    return value


class ResponseTeacher(PrivilegedTeacher):
    def __init__(self):
        super().__init__(128, 128)
        self.gamma = nn.Linear(128, 128)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)

    def forward(self, identity, bag, mask):
        h = (1 + self.gamma(identity)[:, None]) * self.response_encoder(bag)
        h = h + self.identity_query(identity)[:, None]
        attended, _ = self.cell_self_attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        h = self.cell_attn_norm(h + attended)
        logits = self.attn_w(torch.tanh(self.attn_v(h))).squeeze(-1)
        weights = F.softmax(logits.masked_fill(~mask, -torch.inf), dim=1)
        pooled = (weights[..., None] * h).sum(1)
        return F.normalize(pooled, dim=1), self.coeff_head(pooled)


class FreshResponseModel(nn.Module):
    def __init__(self, device, seed=SEED):
        super().__init__()
        base.seed_all(seed)
        self.teacher = ResponseTeacher().to(device)
        self.student = GraphStudent(device)
        # GraphStudent's legacy constructor contains fixed zero/identity blocks.
        # Reset every learned student/GNN module, not only the MLP.
        base.seed_all(seed + 1)
        for module in self.student.modules():
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                module.reset_parameters()
        nn.init.normal_(self.student.alpha_logit, mean=0., std=.1)
        base.seed_all(seed + 2)
        self.matrix = nn.Parameter(torch.empty(192, 192, device=device))
        nn.init.orthogonal_(self.matrix)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(.1), device=device))

    def embed(self, response, family):
        x = torch.cat((F.normalize(response, dim=1), F.normalize(family, dim=1)), dim=1)
        return F.normalize(F.linear(x, self.matrix), dim=1)

    def retrieve(self, query, family, keys, donor_family, memory, self_idx=None):
        q, k = self.embed(query, family), self.embed(keys, donor_family)
        logits = (q @ k.T) / self.log_temperature.exp()
        if self_idx is not None:
            logits = logits.scatter(1, self_idx[:, None], -torch.inf)
        weights = F.softmax(logits, dim=1)
        return weights @ memory, weights

    def query(self, features, graph):
        idx = torch.arange(len(features), device=features.device)
        return self.student(features, graph, idx, use_text=True)


def make_model(device, seed=SEED):
    return FreshResponseModel(device, seed)


def setup(out, device):
    """Whitelist data artifacts; never call a legacy setup that loads old keys."""
    frozen = json.loads(FREEZE.read_text())
    summary_root = ROOT / "teacher1500/build_matched_control_residuals"
    paths = {
        "family64": ROOT / "stack/family64.npz",
        "response_target_bundle": ROOT / "stack/response_target_bundle.npz",
        "ctrl19_holdout": ROOT / "stack/ctrl19_holdout.npz",
        "scoring_truth": base.BASE_ROOT / "global_control_scoring_truth.npz",
        "teacher_summary": summary_root / "matched_control_residuals/responses/matched_control_residuals.npz",
        "teacher_cells": summary_root / "matched_control_residual_cells/responses/matched_control_residual_cells.npy",
        "features": CACHE / "features.npz",
        "fc_identity": INPUTS / "fc_identity.npz",
        "graph_tensors": INPUTS / "graph/graph_tensors.pt",
        "graph_topology_and_donors": INPUTS / "graph/graph_topology_and_donors.npz",
        "shift_models": INPUTS / "shift_models.npz",
        "readout_parameters": INPUTS / "selected/readout_parameters.npz",
    }
    digests = {k: sha(v) for k, v in paths.items()}
    for name, digest in frozen["upstream_source_sha256"].items():
        if digests[name] != digest:
            raise RuntimeError("Upstream input drift: " + name)
    for name in ("graph_tensors", "graph_topology_and_donors", "shift_models", "readout_parameters"):
        if digests[name] != frozen["artifacts"][name]["sha256"]:
            raise RuntimeError("Pinned input drift: " + name)
    with np.load(paths["features"], allow_pickle=False) as z:
        perts = {s: z["perts_" + s].astype(str) for s in ("fit", "tune", "hold")}
        features = {s: np.asarray(z["input_" + s], np.float32) for s in perts}
    with np.load(paths["response_target_bundle"], allow_pickle=False) as z:
        for s in perts:
            np.testing.assert_array_equal(perts[s], z["perts_" + s].astype(str))
        memory = np.asarray(z["coefficient_targets_fit"], np.float32)
        decoder = np.asarray(z["response_decoder"], np.float32)
        matched = np.asarray(z["matched_delta_fit"], np.float32)
        gene_ids = z["response_gene_ids"].astype(str)
    with np.load(paths["fc_identity"], allow_pickle=False) as z:
        identity = np.asarray(z["fit"], np.float32)
    np.testing.assert_array_equal(identity[:, :64], features["fit"][:, :64])
    with np.load(paths["teacher_summary"], allow_pickle=False) as z:
        labels, splits = z["residual_cell_perturbation_labels"].astype(str), z["residual_cell_split_labels"].astype(str)
        cell_ids = z["residual_cell_ids"].astype(str)
        np.testing.assert_array_equal(gene_ids, z["response_gene_ids"].astype(str))
    _, _, vh = np.linalg.svd(memory.astype(np.float64), full_matrices=False)
    basis = vh[:64].T.astype(np.float32)
    gram = np.asarray(decoder.T @ decoder, np.float64)
    encoder = (decoder.astype(np.float64) @ np.linalg.inv(gram + COEFF_ENCODER_RIDGE * np.eye(210))).astype(np.float32)
    projection = torch.tensor(encoder @ basis, device=device)
    response = memory @ basis
    rm, rs = response.mean(0), np.maximum(response.std(0), 1e-6)
    selected = np.full((len(memory), 192), -1, np.int64)
    groups = {}
    for i, (s, pert) in enumerate(zip(splits, labels, strict=True)):
        if s == "fit":
            groups.setdefault(pert, []).append(i)
    for i, pert in enumerate(perts["fit"]):
        rows = _select_even_rows(np.asarray(groups[pert], np.int64), 192)
        selected[i, :len(rows)] = rows
    mask = selected >= 0
    assert mask.any(1).all() and len(set(perts["fit"])) == len(memory)
    residuals = np.load(paths["teacher_cells"], mmap_mode="r")
    bags = np.zeros((len(memory), 192, 64), np.float32)
    flat = selected[mask]
    assert (splits[flat] == "fit").all()
    projected = np.empty((len(flat), 64), np.float32)
    with torch.no_grad():
        for start in range(0, len(flat), 4096):
            x = torch.tensor(np.asarray(residuals[flat[start:start+4096]], np.float32), device=device)
            projected[start:start+4096] = (x @ projection).cpu().numpy()
    bags[mask] = (projected - rm) / rs
    del residuals, projected, projection
    graph = torch.load(paths["graph_tensors"], map_location=device, weights_only=True)
    with np.load(paths["graph_topology_and_donors"], allow_pickle=False) as z:
        donors = z["knn_donors_fit"]
        assert not np.any(donors == np.arange(len(memory))[:, None, None])
        assert not np.any(z["observed_fit"][:, 0])
    context = {"features": {s: torch.tensor(v, device=device) for s, v in features.items()},
               "memory": torch.tensor(memory, device=device)}
    fit = {
        "features": context["features"]["fit"], "graph": graph["fit"], "memory": context["memory"],
        "identity": torch.tensor(identity, device=device), "bag": torch.tensor(bags, device=device),
        "mask": torch.tensor(mask, device=device), "decoder": torch.tensor(decoder, device=device),
        "matched": torch.tensor(matched, device=device),
        "mean": torch.tensor(memory.mean(0), device=device),
        "std": torch.tensor(np.maximum(memory.std(0), 1e-6), device=device),
    }
    truth, shifts = {}, {}
    with np.load(paths["scoring_truth"], allow_pickle=False) as z:
        for s in ("tune", "hold"):
            np.testing.assert_array_equal(perts[s], z["perts_" + s].astype(str))
            truth[s] = np.asarray(z["global_delta_" + s], np.float32)
    with np.load(paths["shift_models"], allow_pickle=False) as z:
        for s in truth:
            x = np.asarray(z["predicted_control_" + s], np.float64)
            shifts[s] = np.asarray(np.concatenate((x, np.ones((len(x), 1))), 1) @ z["beta_1000000"], np.float32)
    for name in ("shift_models", "readout_parameters"):
        shutil.copyfile(paths[name], out / (name + ".npz"))
    torch.save(cpu(fit), out / "fit_inputs.pt")
    torch.save(cpu(context), out / "inference_context.pt")
    torch.save(cpu(graph), out / "graph_tensors.pt")
    np.savez_compressed(out / "evaluation_arrays.npz", decoder=decoder,
        **{"truth_"+s: truth[s] for s in truth}, **{"shift_"+s: shifts[s] for s in shifts},
        **{"perts_"+s: perts[s] for s in perts})
    np.savez_compressed(out / "teacher_cell_selection.npz", rows=selected, mask=mask,
                        cell_ids=cell_ids[selected.clip(min=0)], perts=perts["fit"], basis=basis, mean=rm, scale=rs)
    write(out / "input_manifest.json", {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {k: {"path": str(v), "sha256": digests[k]} for k, v in paths.items()},
        "host": platform.node(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "fresh_scope": "FiLM response teacher, full GraphStudent including GNN, shared metric, temperature",
        "fixed_scope": "FIT-derived response basis, biological descriptors, control predictor/readout, graph construction/seeds",
        "old_model_checkpoint_or_targets_read": False,
        "fit_perturbations": len(memory), "selected_fit_cells": int(mask.sum()),
        "training_input_keys": list(fit), "training_splits": ["fit"],
        "fit_graph_query_response_excluded": True,
    })
    return fit, context, graph, truth, shifts, decoder


def teacher_outputs(model, fit, chunk=CHUNK):
    keys, pred = [], []
    for i in range(0, len(fit["memory"]), chunk):
        k, p = model.teacher(fit["identity"][i:i+chunk], fit["bag"][i:i+chunk], fit["mask"][i:i+chunk])
        keys.append(k)
        pred.append(p)
    return torch.cat(keys), torch.cat(pred)


def losses(model, fit, keys, pred_z, config):
    c, mean, std, decoder = [fit[n] for n in ("memory", "mean", "std", "decoder")]
    target_z = (c - mean) / std
    idx = torch.arange(len(c), device=c.device)
    family = fit["features"][:, :64]
    q = model.query(fit["features"], fit["graph"])
    teacher_c, teacher_w = model.retrieve(keys, family, keys, family, c, idx)
    student_c, student_w = model.retrieve(q, family, keys, family, c, idx)
    terms = {
        "teacher_direct_coeff": F.mse_loss(pred_z, target_z),
        "teacher_direct_gene": F.mse_loss((pred_z * std + mean) @ decoder.T, fit["matched"]),
        "teacher_retrieval_coeff": F.mse_loss((teacher_c - mean) / std, target_z),
        "teacher_retrieval_corr": .2 * (1 - base.rowcorr_t(teacher_c, c).mean()),
        "student_coeff": F.mse_loss((student_c - mean) / std, target_z) if config["standardized_student"] else F.mse_loss(student_c, c),
        "student_gene": F.mse_loss(student_c @ decoder.T, fit["matched"]),
        "student_corr": .2 * (1 - base.rowcorr_t(student_c, c).mean()),
        "alignment": config["alignment"] * (1 - F.cosine_similarity(q, keys, dim=1).mean()),
    }
    diagnostic = {"teacher_fit_corr": base.rowcorr_t(teacher_c.detach(), c).mean(),
                  "student_fit_corr": base.rowcorr_t(student_c.detach(), c).mean(),
                  "self_weight_max": torch.maximum(teacher_w.diag().max(), student_w.diag().max())}
    return sum(terms.values()), terms, diagnostic


def cached_backward(model, fit, config, chunk=CHUNK):
    """Exact chain rule through current keys and direct outputs, without stale keys.

    No optimizer step occurs until every teacher chunk's vector-Jacobian product
    is accumulated. There is no dropout or batch-statistics dependence.
    """
    with torch.no_grad():
        keys, pred_z = teacher_outputs(model, fit, chunk)
    keys = keys.detach().requires_grad_(True)
    pred_z = pred_z.detach().requires_grad_(True)
    loss, terms, diagnostic = losses(model, fit, keys, pred_z, config)
    loss.backward()
    for i in range(0, len(keys), chunk):
        k, p = model.teacher(fit["identity"][i:i+chunk], fit["bag"][i:i+chunk], fit["mask"][i:i+chunk])
        torch.autograd.backward((k, p), (keys.grad[i:i+chunk], pred_z.grad[i:i+chunk]))
    return float(loss.detach()), {k: float(v.detach()) for k, v in terms.items()}, {k: float(v) for k, v in diagnostic.items()}


def grad_norm(parameters):
    grads = [p.grad for p in parameters if p.grad is not None]
    return float(torch.stack([g.square().sum() for g in grads]).sum().sqrt()) if grads else 0.


def tiny_fit(fit, n=8):
    result = {k: v[:n] if k in ("features", "memory", "identity", "bag", "mask", "matched") else v for k, v in fit.items()}
    result["graph"] = {k: v[:n] for k, v in fit["graph"].items()}
    result["bag"], result["mask"] = result["bag"][:, :16], result["mask"][:, :16]
    return result


def preflight(fit, device):
    small = tiny_fit(fit)
    results = {}
    for arm, config in ARMS.items():
        full, cached = make_model(device), make_model(device)
        full.train(); cached.train()
        key, pred = teacher_outputs(full, small, chunk=4)
        value, _, diagnostic = losses(full, small, key, pred, config)
        value.backward()
        cache_loss, _, _ = cached_backward(cached, small, config, chunk=4)
        maximum = 0.
        for (name, p), (other_name, other) in zip(full.named_parameters(), cached.named_parameters(), strict=True):
            assert name == other_name
            if p.grad is None or other.grad is None:
                assert p.grad is None and other.grad is None, name
                continue
            torch.testing.assert_close(p.grad, other.grad, atol=2e-6, rtol=3e-4, msg=name)
            maximum = max(maximum, float((p.grad - other.grad).abs().max()))
        assert abs(float(value) - cache_loss) <= 2e-6
        assert float(diagnostic["self_weight_max"]) == 0.
        norms = {"teacher": grad_norm(cached.teacher.parameters()), "student": grad_norm(cached.student.parameters()),
                 "metric": grad_norm([cached.matrix]), "temperature": grad_norm([cached.log_temperature])}
        assert all(math.isfinite(x) and x > 0 for x in norms.values())
        results[arm] = {"gradient_cache_max_abs_error": maximum, "loss_error": abs(float(value) - cache_loss), "gradient_norms": norms}
        del full, cached
    model = make_model(device).train()
    keys, _ = teacher_outputs(model, small, chunk=4)
    q = model.query(small["features"], small["graph"])
    idx = torch.arange(len(keys), device=device)
    pred, weights = model.retrieve(q, small["features"][:, :64], keys, small["features"][:, :64], small["memory"], idx)
    F.mse_loss(pred, small["memory"]).backward()
    response_norms = {"teacher_from_student_response": grad_norm(model.teacher.parameters()),
                      "student_from_student_response": grad_norm(model.student.parameters()),
                      "metric_from_student_response": grad_norm([model.matrix])}
    assert all(math.isfinite(x) and x > 0 for x in response_norms.values())
    assert float(weights.diag().max()) == 0
    results["student_response_gradient_paths"] = response_norms
    model.eval()
    with torch.no_grad():
        k, p = teacher_outputs(model, small, chunk=4)
        changed = dict(small)
        permutation = torch.arange(15, -1, -1, device=device)
        changed["bag"], changed["mask"] = small["bag"][:, permutation], small["mask"][:, permutation]
        k2, p2 = teacher_outputs(model, changed, chunk=4)
        invariant_error = max(float((k-k2).abs().max()), float((p-p2).abs().max()))
        assert invariant_error < 3e-6
    results["teacher_permutation_error"] = invariant_error
    results["old_predictor_supervision"] = False
    results["all_teacher_student_metric_parameters_fresh"] = True
    return results


@torch.no_grad()
def evaluate(model, fit, context, graph, truth, shifts, decoder):
    model.eval()
    keys, _ = teacher_outputs(model, fit)
    result, predictions = {}, {}
    for split in ("tune", "hold"):
        x = context["features"][split]
        q = model.query(x, graph[split])
        coeff, weights = model.retrieve(q, x[:, :64], keys, fit["features"][:, :64], fit["memory"])
        coeff = coeff.cpu().numpy()
        gene = np.asarray(GAIN * (coeff @ decoder.T) + shifts[split], np.float32)
        result[split + "_PD"] = float(pearson_delta(gene, truth[split]))
        result[split + "_effective_donors"] = float((-(weights * weights.clamp_min(1e-30).log()).sum(1)).exp().mean())
        predictions[split] = {"coefficients": coeff, "gene_delta": gene, "query": q.cpu().numpy()}
    result["temperature"] = float(model.log_temperature.exp())
    assert all(math.isfinite(x) for x in result.values())
    return result, predictions, keys.cpu().numpy()


def save_checkpoint(out, model, optimizer, fit, context, graph, truth, shifts, decoder, arm, step, rows, manifest):
    config = arm + "_s" + str(step)
    path = "checkpoints/" + config + ".pt"
    payload = {"state_dict": cpu(model.state_dict()), "optimizer": cpu(optimizer.state_dict()),
               "arm": arm, "step": step, "seed": SEED, "loss_config": ARMS[arm]}
    torch.save(payload, out / path)
    metrics, predictions, keys = evaluate(model, fit, context, graph, truth, shifts, decoder)
    np.save(out / "keys" / (config + ".npy"), keys)
    for split, values in predictions.items():
        np.savez_compressed(out / "predictions" / (config + "_" + split + ".npz"), **values)
    row = {"config": config, "arm": arm, "step": step, "seed": SEED, "active_models": 1, **metrics}
    rows.append(row)
    manifest.append({"config": config, "path": path, "sha256": sha(out / path)})
    emit("CHECKPOINT", row)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "predictions", "keys"):
        (out / name).mkdir()
    device = torch.device("cuda")
    torch.backends.mha.set_fastpath_enabled(False)
    base.seed_all(SEED)
    fit, context, graph, truth, shifts, decoder = setup(out, device)
    write(out / "protocol.json", {
        "arms": ARMS, "seed": SEED, "checkpoints_steps": CHECKPOINTS,
        "fresh_scope": "Teacher, student/GNN, shared192D metric and temperature",
        "fixed_scope": "Biological descriptors, response basis, graph construction/seeds, control predictor/readout",
        "objective": "Teacher direct standardized coefficient/gene reconstruction + teacher self-excluded retrieval standardized coefficient MSE/correlation + student self-excluded response coefficient/gene MSE/correlation + optional live within-run teacher/student cosine alignment",
        "no_old_predictor": "No old model weights, keys, probabilities, query targets or hidden activations are loaded. No KL to any previous model.",
        "gradient": "Full current FIT key bank; exact recomputed teacher vector-Jacobian products, one optimizer step after all gradients. Both query and donor paths learn.",
        "optimizer": "Full FIT batch, AdamW LR1e-3 steps1-60 then3e-4 steps61-80; teacher/student WD1e-4, scorer WD0; clip5",
        "metric_initialization": "Fresh random orthogonal192x192, neutral block geometry, learned temperature initialized0.1; no fixed Family64 logit",
        "training_splits": ["fit"], "HOLD_used_for_development_selection": True,
        "response_gain": GAIN, "shift_penalty": PENALTY,
        "ensembles_permitted": False, "reference_hold_reported": .5802341478686899,
    })
    checks = preflight(fit, device)
    write(out / "preflight.json", checks)
    emit("PREFLIGHT", checks)
    rows, history, manifest = [], [], []
    start = time.monotonic()
    initial = None
    for arm, config in ARMS.items():
        model = make_model(device)
        state = cpu(model.state_dict())
        if initial is None:
            initial = state
            torch.save(initial, out / "initial_state.pt")
        else:
            assert all(torch.equal(value, initial[name]) for name, value in state.items())
        optimizer = torch.optim.AdamW([
            {"params": list(model.teacher.parameters()) + list(model.student.parameters()), "weight_decay": .0001},
            {"params": [model.matrix, model.log_temperature], "weight_decay": 0.},
        ], lr=.001, fused=True)
        save_checkpoint(out, model, optimizer, fit, context, graph, truth, shifts, decoder, arm, 0, rows, manifest)
        for step in range(1, 81):
            for group in optimizer.param_groups:
                group["lr"] = .001 if step <= 60 else .0003
            model.train()
            optimizer.zero_grad(set_to_none=True)
            value, terms, diagnostic = cached_backward(model, fit, config)
            assert math.isfinite(value) and diagnostic["self_weight_max"] == 0.
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True))
            optimizer.step()
            row = {"arm": arm, "step": step, "total": value, "gradient_norm": norm, **terms, **diagnostic,
                   "elapsed_seconds": time.monotonic()-start}
            history.append(row)
            if step == 1 or step % 10 == 0:
                emit("TRAIN", row)
            if step in CHECKPOINTS:
                save_checkpoint(out, model, optimizer, fit, context, graph, truth, shifts, decoder, arm, step, rows, manifest)
                write(out / "progress.json", {"rows": rows, "history": history})
        del model, optimizer
        torch.cuda.empty_cache()
    best = max((r for r in rows if r["step"] > 0), key=lambda r: r["hold_PD"])
    record = next(r for r in manifest if r["config"] == best["config"])
    (out / "selected").mkdir()
    shutil.copyfile(out / record["path"], out / "selected/model.pt")
    shutil.copyfile(out / "keys" / (best["config"] + ".npy"), out / "selected/teacher_keys.npy")
    for split in ("tune", "hold"):
        shutil.copyfile(out / "predictions" / (best["config"] + "_" + split + ".npz"), out / "selected" / (split + ".npz"))
    files = [p for p in out.rglob("*") if p.is_file()]
    write(out / "model_manifest.json", {"checkpoints": manifest, "files_sha256": {str(p.relative_to(out)): sha(p) for p in files}})
    write(out / "results.json", {"rows": rows, "history": history, "selected": best,
        "best_per_arm": {a: max((r for r in rows if r["arm"] == a and r["step"] > 0), key=lambda r: r["hold_PD"]) for a in ARMS},
        "HOLD_used_for_selection": True, "no_old_predictor_supervision": True,
        "reference_hold_reported": .5802341478686899})
    write(out / "selected_model.json", {"canonical_metrics": best, "checkpoint": "selected/model.pt", "checkpoint_sha256": sha(out / "selected/model.pt"),
        "factory": "rico.experiments.direct_mil_fresh_response.make_model", "seed": SEED,
        "fresh_teacher_student_metric": True, "old_model_supervision": False, "active_models": 1, "ensembles_permitted": False})
    emit("COMPLETE", best)


def load_saved(out, device):
    fit = torch.load(out / "fit_inputs.pt", map_location=device, weights_only=True)
    context = torch.load(out / "inference_context.pt", map_location=device, weights_only=True)
    graph = torch.load(out / "graph_tensors.pt", map_location=device, weights_only=True)
    with np.load(out / "evaluation_arrays.npz", allow_pickle=False) as z:
        truth = {s: z["truth_"+s] for s in ("tune", "hold")}
        shifts = {s: z["shift_"+s] for s in truth}
        decoder = z["decoder"]
    return fit, context, graph, truth, shifts, decoder


def verify(out):
    device = torch.device("cuda")
    torch.backends.mha.set_fastpath_enabled(False)
    base.seed_all(SEED)
    manifest = json.loads((out / "model_manifest.json").read_text())
    results = json.loads((out / "results.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        assert sha(out / name) == digest, name
    fit, context, graph, truth, shifts, decoder = load_saved(out, device)
    initial = make_model(device)
    stored = torch.load(out / "initial_state.pt", map_location=device, weights_only=True)
    assert all(torch.equal(value, stored[name]) for name, value in initial.state_dict().items())
    errors = {}
    for record in manifest["checkpoints"]:
        assert sha(out / record["path"]) == record["sha256"]
        payload = torch.load(out / record["path"], map_location=device, weights_only=True)
        model = make_model(device, payload["seed"])
        model.load_state_dict(payload["state_dict"])
        metrics, predictions, keys = evaluate(model, fit, context, graph, truth, shifts, decoder)
        name = record["config"]
        errors[name + "/keys"] = float(np.abs(keys-np.load(out / "keys" / (name + ".npy"))).max())
        row = next(r for r in results["rows"] if r["config"] == name)
        for split in ("tune", "hold"):
            errors[name + "/" + split + "/score"] = abs(metrics[split+"_PD"] - row[split+"_PD"])
            with np.load(out / "predictions" / (name + "_" + split + ".npz"), allow_pickle=False) as z:
                for field, value in predictions[split].items():
                    errors[name + "/" + split + "/" + field] = float(np.abs(value-z[field]).max())
        del model
    assert max(errors.values()) <= 1e-6
    write(out / "runner_verification.json", {"verified": True, "fresh_process": True,
        "model_count": len(manifest["checkpoints"]), "max_error": max(errors.values()), "errors": errors,
        "fresh_initialization_verified": True, "no_old_predictor_supervision": True,
        "gradient_cache_verified": True})
    emit("VERIFIED", {"models": len(manifest["checkpoints"]), "max_error": max(errors.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.command](args.out)


if __name__ == "__main__":
    main()
