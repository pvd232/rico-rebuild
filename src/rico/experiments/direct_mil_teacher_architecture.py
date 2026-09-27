"""Matched F+C teacher ablations: mean blending, FiLM, and a retrieval-key projection."""
from __future__ import annotations

import argparse
import copy
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments import direct_mil_fc_shift_confirmation as previous

heads, prior, base, panel = previous.heads, previous.prior, previous.base, previous.panel
keys_for, emit, PrivilegedTeacher = heads.keys_for, prior.emit, heads.PrivilegedTeacher
PREVIOUS = base.EXP / "fc_shift_confirmation/36290638911-1"
SEEDS = previous.SEEDS
SEED = SEEDS[0]
ARMS = ("baseline", "mean_pool", "film", "key_projection")


def set_seed(seed):
    global SEED
    SEED = seed
    previous.set_seed(seed)


class ArchitectureTeacher(heads.ConditionedTeacher):
    def __init__(self, arm):
        super().__init__(128, 4)
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        if arm == "mean_pool":
            self.mean_logit = nn.Parameter(torch.tensor(math.log(.1 / .9)))
        elif arm == "film":
            with torch.random.fork_rng(devices=[]):
                self.gamma = nn.Linear(128, 128)
                nn.init.zeros_(self.gamma.weight)
                nn.init.zeros_(self.gamma.bias)
        elif arm == "key_projection":
            with torch.random.fork_rng(devices=[]):
                self.key_projection = nn.Linear(128, 128, bias=False)
                nn.init.eye_(self.key_projection.weight)

    def details(self, identity, bag, mask):
        cell_h = self.response_encoder(bag)
        identity_h = self.identity_query(identity)
        if self.arm == "film":
            gamma = self.gamma(identity)
            value_h = (1. + gamma[:, None, :]) * cell_h + identity_h[:, None, :]
        else:
            gamma = None
            value_h = cell_h + identity_h[:, None, :]
        context, _ = self.cell_self_attn(value_h, value_h, value_h, key_padding_mask=~mask, need_weights=False)
        value_h = self.cell_attn_norm(value_h + context)
        logits = self.attn_w(torch.tanh(self.attn_v(value_h))).squeeze(-1)
        weights = torch.softmax(logits.masked_fill(~mask, -1.e9), dim=1)
        pooled = torch.sum(weights[:, :, None] * value_h, dim=1)
        effective_weights = weights
        mean_weight = None
        if self.arm == "mean_pool":
            mean_weight = torch.sigmoid(self.mean_logit)
            uniform = mask.float() / mask.sum(1, keepdim=True)
            mean = torch.sum(uniform[:, :, None] * value_h, dim=1)
            pooled = (1. - mean_weight) * pooled + mean_weight * mean
            effective_weights = (1. - mean_weight) * weights + mean_weight * uniform
        key_input = self.key_projection(pooled) if self.arm == "key_projection" else pooled
        return {"key": F.normalize(key_input, dim=1), "coeff": self.coeff_head(pooled),
                "weights": weights, "effective_weights": effective_weights, "pooled": pooled,
                "gamma": gamma, "mean_weight": mean_weight}

    def forward(self, identity, bag, mask):
        result = self.details(identity, bag, mask)
        return result["key"], result["coeff"]


def preflight(source, device, seed):
    set_seed(seed)
    reference = heads.ConditionedTeacher(128, 4).to(device).eval()
    identity = torch.tensor(source.identity["fit"][:3], device=device)
    bag = torch.tensor(source.bags_fit[:3, :8], device=device)
    mask = torch.tensor([[1]*8, [1]*5+[0]*3, [1]*3+[0]*5], device=device, dtype=torch.bool)
    permutation = torch.tensor([7, 1, 5, 0, 3, 6, 2, 4], device=device)
    result = {}
    with torch.no_grad():
        reference_outputs = reference(identity, bag, mask)
    for arm in ARMS:
        set_seed(seed)
        model = ArchitectureTeacher(arm).to(device).eval()
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        with torch.no_grad():
            original = model(identity, bag, mask)
            if arm != "mean_pool":
                error = max(float((a-b).abs().max()) for a,b in zip(original, reference_outputs))
                if error > 1e-6:
                    raise RuntimeError(f"Initial function drift: {arm}")
            else:
                old = model.mean_logit.clone()
                model.mean_logit.fill_(-40.)
                pure_attention = model(identity, bag, mask)
                error = max(float((a-b).abs().max()) for a,b in zip(pure_attention, reference_outputs))
                model.mean_logit.copy_(old)
                if error > 1e-6:
                    raise RuntimeError("Mean gate does not recover attention baseline")
            shuffled = model(identity, bag[:, permutation], mask[:, permutation])
            permutation_error = max(float((a-b).abs().max()) for a,b in zip(original, shuffled))
            padded = bag.clone()
            padded[~mask] = 123.45
            changed = model(identity, padded, mask)
            padding_error = max(float((a-b).abs().max()) for a,b in zip(original, changed))
            if max(permutation_error, padding_error) > 2e-6:
                raise RuntimeError("Cell order/padding invariant failed")
            if arm == "key_projection":
                model.key_projection.weight[0, 0] += .2
                altered = model(identity, bag, mask)
                torch.testing.assert_close(altered[1], original[1], rtol=0, atol=0)
                if float((altered[0]-original[0]).abs().max()) <= 1e-8:
                    raise RuntimeError("Key projection is inactive")
                model.key_projection.weight[0, 0] -= .2
        # A fixed directional probe avoids the constant squared norm of a normalized key.
        model.zero_grad(set_to_none=True)
        key, coeff = model(identity, bag, mask)
        probe = torch.linspace(-1., 1., 128, device=device)
        loss = (key * probe).sum() + coeff.square().mean()
        loss.backward()
        gradients = {}
        for name, parameter in model.named_parameters():
            if name in ("mean_logit", "gamma.weight", "gamma.bias", "key_projection.weight"):
                norm = float(parameter.grad.norm()) if parameter.grad is not None else 0.
                if not math.isfinite(norm) or norm <= 1e-10:
                    raise RuntimeError("New branch has no gradient: " + name)
                gradients[name] = norm
        result[arm] = {"common_initial_parameters_equal": True, "initial_or_zero_gate_function_error": error,
                       "permutation_error": permutation_error, "padding_error": padding_error,
                       "new_parameter_gradient_norms": gradients}
        del model
    del reference
    return result


@torch.no_grad()
def architecture_diagnostic(model, source, device):
    model.eval()
    arrays = {name: [] for name in ("raw_entropy", "effective_entropy", "raw_effective_cells",
                                   "effective_cells", "effective_fraction", "maximum_cell_weight", "gamma_abs")}
    for start in range(0, len(source.identity["fit"]), 128):
        identity = torch.tensor(source.identity["fit"][start:start+128], device=device)
        bag = torch.tensor(source.bags_fit[start:start+128], device=device)
        mask = torch.tensor(source.masks_fit[start:start+128], device=device)
        detail = model.details(identity, bag, mask)
        n = mask.sum(1)
        raw, weight = detail["weights"], detail["effective_weights"]
        raw_ess = 1. / raw.square().sum(1)
        ess = 1. / weight.square().sum(1)
        values = {
            "raw_entropy": -(raw * raw.clamp_min(1e-30).log()).sum(1) / n.float().log(),
            "effective_entropy": -(weight * weight.clamp_min(1e-30).log()).sum(1) / n.float().log(),
            "raw_effective_cells": raw_ess, "effective_cells": ess, "effective_fraction": ess / n,
            "maximum_cell_weight": weight.max(1).values,
        }
        if detail["gamma"] is not None:
            values["gamma_abs"] = detail["gamma"].abs().flatten()
        for name, value in values.items():
            arrays[name].append(value.cpu().numpy())
    summary = {}
    for name, chunks in arrays.items():
        if chunks:
            values = np.concatenate(chunks)
            summary[name] = {"mean": float(values.mean()), "median": float(np.median(values)),
                             "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95))}
    result = {"FIT_bags": len(source.identity["fit"]), "arm": model.arm, "pooling": summary}
    if model.arm == "mean_pool":
        result["learned_mean_weight"] = float(torch.sigmoid(model.mean_logit))
    if model.arm == "film":
        result["gamma_weight_norm"] = float(model.gamma.weight.norm())
        result["gamma_bias_norm"] = float(model.gamma.bias.norm())
    if model.arm == "key_projection":
        w = model.key_projection.weight
        singular = torch.linalg.svdvals(w)
        result["key_projection_delta_from_identity"] = float((w-torch.eye(128, device=device)).norm())
        result["key_projection_singular_min"] = float(singular.min())
        result["key_projection_singular_max"] = float(singular.max())
    return result

def train_teacher(arm, bag_np, source, out, device, factory, *, allow_response_input_change=False):
    start=time.monotonic();base.seed_all(SEED)
    model=factory(bag_np.shape[-1]).to(device)
    # Confirm input widening did not reinitialize common attention/MLP parameters.
    base.seed_all(SEED);reference=PrivilegedTeacher(64,128)
    for name,value in reference.state_dict().items():
        allowed = {"identity_query.0.weight"}
        if allow_response_input_change:
            allowed.add("response_encoder.0.weight")
        if name not in allowed or value.shape==model.state_dict()[name].shape:
            torch.testing.assert_close(value,model.state_dict()[name].cpu(),rtol=0,atol=0)
    del reference
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    identity=torch.tensor(source.identity["fit"],device=device)
    bag=torch.as_tensor(bag_np,device=device);mask=torch.tensor(source.masks_fit,device=device)
    coeff=torch.tensor(source.coeff["fit"],device=device)
    mean=torch.tensor(source.coefficient_mean,device=device)
    std=torch.tensor(source.coefficient_std,device=device)
    coeff_z=(coeff-mean)/std
    decoder=torch.tensor(source.decoder,device=device);matched=torch.tensor(source.matched_fit,device=device)
    gen=torch.Generator(device=device).manual_seed(SEED+91)
    best=None;history=[];n=len(identity)
    for epoch in range(1,41):
        model.eval()
        with torch.no_grad():lagged=keys_for(model,identity,bag,mask).detach()
        model.train();order=torch.randperm(n,generator=gen,device=device);losses=[]
        for st in range(0,n,128):
            idx=order[st:st+128];key,pred_z=model(identity[idx],bag[idx],mask[idx])
            pred=pred_z*std+mean
            logits=key@lagged.T/.10
            logits[torch.arange(len(idx),device=device),idx]=-1e9
            retr=torch.softmax(logits,1)@coeff
            parts=(F.mse_loss(pred_z,coeff_z[idx]),F.mse_loss(pred@decoder.T,matched[idx]),
                F.mse_loss((retr-mean)/std,coeff_z[idx]),.2*(1-base.rowcorr_t(retr,coeff[idx]).mean()))
            loss=sum(parts)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite teacher loss")
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            losses.append([float(x.detach()) for x in parts])
        if epoch==1 or epoch%5==0:
            model.eval()
            with torch.no_grad():
                keys=keys_for(model,identity,bag,mask)
                logits=keys@keys.T/.10;logits.fill_diagonal_(-1e9)
                retr=torch.softmax(logits,1)@coeff
                score=float(base.rowcorr_t(retr,coeff).mean())
            row={"epoch":epoch,"fit_loo_coeff_rowcorr":score,
                "loss_parts_mean":np.mean(losses,0).tolist(),"elapsed_seconds":time.monotonic()-start}
            history.append(row);emit("TEACHER",{"arm":arm,**row})
            if best is None or score>best["score"]:
                best={"score":score,"epoch":epoch,"state":copy.deepcopy(
                    {k:v.detach().cpu() for k,v in model.state_dict().items()})}
    model.load_state_dict(best["state"]);model.eval()
    keys=keys_for(model,identity,bag,mask).cpu().numpy()
    folder=out/arm;folder.mkdir(exist_ok=True)
    torch.save({"state_dict":best["state"],"input_dim":bag_np.shape[-1],"identity_dim":source.identity["fit"].shape[1],"heads":model.heads,"no_identity":model.no_identity,
        "epoch":best["epoch"]},folder/"teacher.pt")
    np.save(folder/"teacher_keys.npy",keys)
    meta={"selected_epoch":best["epoch"],"fit_loo_coeff_rowcorr":best["score"],
        "history":history,"parameter_count":sum(p.numel() for p in model.parameters()),
        "seconds":time.monotonic()-start,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
        "selection":"Original FIT LOO rule; no TUNE/HOLD response cells",
        "common_initial_weights_exactly_equal":True}
    reloaded=factory(bag_np.shape[-1]).to(device)
    reloaded.load_state_dict(torch.load(folder/"teacher.pt",map_location=device,weights_only=True)["state_dict"])
    reloaded.eval()
    replay=keys_for(reloaded,identity,bag,mask).cpu().numpy()
    replay_error=float(np.max(np.abs(replay-keys)))
    if replay_error>1e-6:raise RuntimeError("Saved teacher replay mismatch")
    meta["saved_teacher_replay_max_error"]=replay_error
    meta["architecture_diagnostic"]=architecture_diagnostic(reloaded,source,device)
    base.write_json(folder/"teacher.json",meta)
    del reloaded,model,opt,bag,identity,mask,lagged
    torch.cuda.empty_cache()
    return keys,meta



def folder_for(out, seed, arm):
    return out / "models" / str(seed) / arm


def model_record(out, seed, arm):
    folder = folder_for(out, seed, arm)
    return {"seed": seed, "arm": arm, "folder": str(folder.relative_to(out)),
            "teacher_sha256": base.sha(folder / "teacher.pt"),
            "teacher_keys_sha256": base.sha(folder / "teacher_keys.npy"),
            "student_sha256": base.sha(folder / "student.pt")}


@torch.no_grad()
def replay_model(out, record, source, data, errors, prefix):
    folder = out / record["folder"]
    for name, key in (("teacher.pt", "teacher_sha256"), ("teacher_keys.npy", "teacher_keys_sha256"), ("student.pt", "student_sha256")):
        if base.sha(folder / name) != record[key]:
            raise RuntimeError("Checkpoint hash drift: " + str(folder / name))
    teacher = ArchitectureTeacher(record["arm"]).to(data["device"]).eval()
    teacher.load_state_dict(torch.load(folder / "teacher.pt", map_location=data["device"], weights_only=True)["state_dict"])
    identity = torch.tensor(source.identity["fit"], device=data["device"])
    bag = torch.tensor(source.bags_fit, device=data["device"])
    mask = torch.tensor(source.masks_fit, device=data["device"])
    keys = keys_for(teacher, identity, bag, mask).cpu().numpy()
    previous.assert_error(errors, prefix + "/teacher_keys", keys, np.load(folder / "teacher_keys.npy"))
    diagnostic = architecture_diagnostic(teacher, source, data["device"])
    del teacher, identity, bag, mask
    student = prior.DirectMILStudent(176).to(data["device"]).eval()
    student.load_state_dict(torch.load(folder / "student.pt", map_location=data["device"], weights_only=True)["state_dict"])
    local = dict(data, keys=F.normalize(torch.tensor(keys, device=data["device"]), dim=1))
    for split in ("tune", "hold"):
        actual = panel.predict(student, "aligned_legacy", local, split)
        with np.load(folder / (split + ".npz"), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["perts"].astype(str), source.perts[split])
            for key in panel.PREDICTION_FIELDS:
                previous.assert_error(errors, prefix + "/" + split + "/" + key, actual[key], z[key])
    del student
    return diagnostic


def geometry_across_seeds(out):
    count = len(np.load(folder_for(out, SEEDS[0], "baseline") / "teacher_keys.npy"))
    indices = np.linspace(0, count - 1, 128, dtype=int)
    triangles = np.triu_indices(128, 1)
    result = {}
    for arm in ARMS:
        vectors = {}
        for seed in SEEDS:
            keys = np.load(folder_for(out, seed, arm) / "teacher_keys.npy")[indices]
            keys = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
            vectors[seed] = (keys @ keys.T)[triangles]
        result[arm] = {str(a) + "_" + str(b): float(np.corrcoef(vectors[a], vectors[b])[0, 1])
                       for a, b in ((SEEDS[0], SEEDS[1]), (SEEDS[0], SEEDS[2]), (SEEDS[1], SEEDS[2]))}
    return {"FIT_indices": indices.tolist(), "measure": "Correlation of teacher key cosine similarities; invariant to global rotations",
            "correlations": result}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    set_seed(SEEDS[0])
    base.write_json(out / "protocol.json", {
        "arms": ARMS, "seeds": SEEDS, "new_teacher_student_pairs": 9,
        "teacher_budget": 40, "teacher_selection": "Original FIT LOO rule",
        "student_epochs": 16, "baseline": "Three cached F+C teacher/student pairs, exact replay required",
        "mean_pool": "Global learned convex mean share, sigmoid(logit), initialized .1; other share is attention",
        "film": "(1+gamma(F+C))*response_embedding + original_identity_embedding; gamma affine and zero initialized",
        "key_projection": "Identity-initialized bias-free 128x128 linear projection for retrieval key; coefficient head unchanged",
        "selection": "Highest mean TUNE among variants beating baseline mean and winning >=2/3 paired seeds, else baseline",
        "canonical_seed": SEEDS[0], "prior_HOLD_seen": True, "HOLD_scoring": "After saved final TUNE selection",
        "fixed": "F+C descriptors, response64,4heads,176D K1 student,losses,40/16 budgets,upstream representations,shift1000 and scoring population",
    })
    source, data = prior.prepare(out)
    source = previous.fc_source(source, out)
    previous_manifest = panel.read_json(Path("reports/fc_shift_confirmation_20260926/model_manifest.json"))
    expected_rows = panel.read_json(Path("reports/fc_shift_confirmation_20260926/results.json"))["rows"]
    expected = {r["seed"]: r for r in expected_rows if r["config"] == "plain_r1000"}
    shutil.copyfile(PREVIOUS / "cloud_results.ref.json", out / "upstream_cloud.ref.json")
    shutil.copyfile(PREVIOUS / "shift_models.npz", out / "shift_models.npz")
    if base.sha(out / "shift_models.npz") != previous_manifest["shift_models_sha256"]:
        raise RuntimeError("Shift archive drift")
    errors = {}
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for split in ("tune", "hold"):
            previous.assert_error(errors, "fixed_shift/" + split, data["shifts"][split], z["shift_1000_" + split])
    rows, records, checks = [], [], {}
    for seed in SEEDS:
        set_seed(seed)
        seed_out = out / "models" / str(seed)
        seed_out.mkdir(parents=True)
        checks[str(seed)] = preflight(source, data["device"], seed)
        base.write_json(out / "preflight.json", checks)
        old = next(r for r in previous_manifest["models"] if r["seed"] == seed and r["model"] == "plain")
        baseline_dir = folder_for(out, seed, "baseline")
        shutil.copytree(PREVIOUS / old["folder"], baseline_dir)
        record = model_record(out, seed, "baseline")
        for key in ("teacher_sha256", "teacher_keys_sha256", "student_sha256"):
            if record[key] != old[key]:
                raise RuntimeError("Cached baseline hash drift")
        diagnostic = replay_model(out, record, source, data, errors, f"baseline/{seed}")
        base.write_json(baseline_dir / "architecture_diagnostic.json", diagnostic)
        meta = panel.read_json(baseline_dir / "teacher.json")
        with np.load(baseline_dir / "tune.npz", allow_pickle=False) as z:
            tune = float(panel.pearson_delta(z["gene_delta"], data["truth_tune"]))
        if abs(tune - expected[seed]["tune_PD"]) > 2e-6:
            raise RuntimeError("Baseline TUNE drift")
        rows.append({"seed": seed, "arm": "baseline", "tune_PD": tune, "reused": True,
                     "teacher_epoch": meta["selected_epoch"], "teacher_FIT_LOO": meta["fit_loo_coeff_rowcorr"],
                     "teacher_parameters": meta["parameter_count"], **record})
        records.append(record)
        for arm in ARMS[1:]:
            set_seed(seed)
            keys, meta = train_teacher(arm, source.bags_fit, source, seed_out, data["device"],
                                       lambda unused, arm=arm: ArchitectureTeacher(arm))
            student_row = prior.student(arm, keys, data, seed_out)
            record = model_record(out, seed, arm)
            base.write_json(folder_for(out, seed, arm) / "architecture_diagnostic.json", meta["architecture_diagnostic"])
            row = {"seed": seed, "arm": arm, "tune_PD": student_row["tune_PD"], "reused": False,
                   "teacher_epoch": meta["selected_epoch"], "teacher_FIT_LOO": meta["fit_loo_coeff_rowcorr"],
                   "teacher_parameters": meta["parameter_count"], **record}
            rows.append(row)
            records.append(record)
            emit("ARCHITECTURE_TUNE", row)
            base.write_json(out / "progress.json", {"rows": rows, "models": records})
    by = {(r["seed"], r["arm"]): r for r in rows}
    summary = []
    for arm in ARMS:
        tunes = [by[(s, arm)]["tune_PD"] for s in SEEDS]
        baseline_tunes = [by[(s, "baseline")]["tune_PD"] for s in SEEDS]
        delta = np.asarray(tunes) - baseline_tunes
        summary.append({"arm": arm, "tune_mean": float(np.mean(tunes)), "tune_sd": float(np.std(tunes, ddof=1)),
                        "tune_delta_vs_baseline": float(delta.mean()), "TUNE_seed_wins": int((delta > 0).sum()),
                        "eligible": bool(arm == "baseline" or (delta.mean() > 0 and (delta > 0).sum() >= 2))})
    selected = max((r for r in summary if r["eligible"]), key=lambda r: r["tune_mean"])["arm"]
    base.write_json(out / "tune_freeze.json", {"selected": selected, "summary": summary, "rows": rows,
                                            "HOLD_opened_in_this_run": False, "prior_HOLD_seen": True,
                                            "canonical_seed": SEEDS[0]})
    base.write_json(out / "model_manifest.json", {"models": records, "shift_models_sha256": base.sha(out / "shift_models.npz")})
    with np.load(source.scoring_path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str), source.perts["hold"])
        truth = np.asarray(z["global_delta_hold"], np.float32)
    scores = {}
    baseline_errors = []
    for row in rows:
        with np.load(out / row["folder"] / "hold.npz", allow_pickle=False) as z:
            row["hold_PD"] = float(panel.pearson_delta(z["gene_delta"], truth))
            scores[(row["seed"], row["arm"])] = panel.pearson_rows(z["gene_delta"], truth)
        if row["arm"] == "baseline":
            baseline_errors.append(abs(row["hold_PD"] - expected[row["seed"]]["hold_PD"]))
        row["hold_delta_vs_paired_baseline"] = float((scores[(row["seed"], row["arm"])] -
                                                     scores[(row["seed"], "baseline")]).mean())
        base.write_json(out / row["folder"] / "metrics.json", row)
        emit("FINAL_ARM", row)
    for row in summary:
        arm = row["arm"]
        holds = [by[(s, arm)]["hold_PD"] for s in SEEDS]
        row.update(hold_mean=float(np.mean(holds)), hold_sd=float(np.std(holds, ddof=1)),
                   hold_delta_vs_baseline=float(np.mean(holds) - np.mean([by[(s, "baseline")]["hold_PD"] for s in SEEDS])))
    comparisons = []
    for arm in ARMS[1:]:
        diff = np.stack([scores[(s, arm)] - scores[(s, "baseline")] for s in SEEDS])
        rng = np.random.default_rng(98721)
        means = []
        for _ in range(2000):
            si = rng.integers(0, len(SEEDS), len(SEEDS))
            pi = rng.integers(0, diff.shape[1], diff.shape[1])
            means.append(float(diff[si][:, pi].mean()))
        comparisons.append({"arm": arm, "HOLD_seed_deltas": diff.mean(1).tolist(), "HOLD_mean_delta": float(diff.mean()),
                            "crossed_seed_perturbation_ci95": np.quantile(means, [.025, .975]).tolist()})
    if max(baseline_errors) > 2e-6:
        raise RuntimeError("Baseline HOLD drift")
    base.write_json(out / "key_geometry_diagnostic.json", geometry_across_seeds(out))
    base.write_json(out / "results.json", {"selected_on_TUNE": selected, "rows": rows, "summary": summary,
                                         "comparisons": comparisons, "canonical_hold_error": max(baseline_errors),
                                         "scope": "Three separate teacher changes; three paired teacher/student seeds; upstream fixed",
                                         "uncertainty": "Exploratory observed HOLD; only three seeds; bootstrap omits selection uncertainty"})
    selected_record = next(r for r in records if r["seed"] == SEEDS[0] and r["arm"] == selected)
    base.write_json(out / "selected_model.json", {"arm": selected, "canonical_seed": SEEDS[0], "model": selected_record,
                                               "canonical_metrics": by[(SEEDS[0], selected)],
                                               "mean_metrics": next(r for r in summary if r["arm"] == selected),
                                               "shift_penalty": 1000, "scoring_truth_sha256": source.diagnostics["source_sha256"]["scoring_truth"]})
    base.write_json(out / "run_checks.json", errors)
    emit("COMPLETE", {"selected": selected, "summary": summary})


def verify(out):
    set_seed(SEEDS[0])
    folder = out / "verification_inputs"
    folder.mkdir()
    source, data = prior.prepare(folder)
    source = previous.fc_source(source, folder)
    errors = panel.read_json(out / "run_checks.json")
    manifest = panel.read_json(out / "model_manifest.json")
    if base.sha(out / "shift_models.npz") != manifest["shift_models_sha256"]:
        raise RuntimeError("Shift model hash drift")
    with np.load(out / "shift_models.npz", allow_pickle=False) as z:
        for split in ("tune", "hold"):
            p = np.asarray(z["predicted_control_" + split], np.float64)
            pa = np.concatenate((p, np.ones((len(p), 1))), 1)
            shift = np.asarray(pa @ z["beta_1000"], np.float32)
            previous.assert_error(errors, "fresh_shift/" + split, shift, data["shifts"][split])
    for record in manifest["models"]:
        diagnostic = replay_model(out, record, source, data, errors, f"fresh/{record['seed']}/{record['arm']}")
        base.write_json(out / record["folder"] / "fresh_architecture_diagnostic.json", diagnostic)
        torch.cuda.empty_cache()
    result = panel.read_json(out / "results.json")
    base.write_json(out / "runner_verification.json", {
        "verified": True, "fresh_process": True, "max_error": max(errors.values()),
        "canonical_hold_error": result["canonical_hold_error"], "errors": errors,
        "model_count": len(manifest["models"]), "teacher_and_student_pairs": 12,
    })
    emit("VERIFIED", {"max_error": max(errors.values()), "model_count": len(manifest["models"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if platform.node() != "mantra-rico-l4" or not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1)
    (run if args.phase == "run" else verify)(args.out)


if __name__ == "__main__":
    main()
