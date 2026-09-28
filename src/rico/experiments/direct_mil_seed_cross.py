"""Controlled teacher initialization x teacher checkpoint x student initialization.

All teachers are rebuilt from observed FIT responses in this run. Eight fresh
student/metric trajectories share a fixed schedule and stopping epoch. Historical
scores are read only after training to verify two exact reproduction anchors.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments import direct_mil_fresh_narrow as prior

core, base = prior.core, prior.base
sha, write, emit, cpu = prior.sha, prior.write, prior.emit, prior.cpu
SEEDS = (123460, 123461)
TEACHER_EPOCHS = (15, 30)
STUDENT_EPOCHS = (0, 4, 8, 12, 16)
ARMS = {f"t{t}_e{e}_s{s}": {"teacher_seed": t, "teacher_epoch": e, "student_seed": s}
        for t in SEEDS for e in TEACHER_EPOCHS for s in SEEDS}


def make_model(device, teacher_seed, student_seed):
    # The existing factory correctly controls all teacher seed globals.
    label = "full_t0115_seed1" if teacher_seed == SEEDS[0] else "full_t0115_seed2"
    assert teacher_seed in SEEDS and student_seed in SEEDS
    model = prior.make_model(device, label)
    old_seed = base.SEED
    try:
        base.SEED = student_seed
        base.seed_all(student_seed + 23)
        model.student = core.GraphStudent(device)
    finally:
        base.SEED = old_seed
    return model


def equal_state(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


def preflight(fit, device):
    models = {(t, s): make_model(device, t, s) for t in SEEDS for s in SEEDS}
    for t in SEEDS:
        assert equal_state(models[t, SEEDS[0]].teacher.state_dict(), models[t, SEEDS[1]].teacher.state_dict())
    for s in SEEDS:
        assert equal_state(models[SEEDS[0], s].student.state_dict(), models[SEEDS[1], s].student.state_dict())
    a, b = models[SEEDS[0], SEEDS[0]], models[SEEDS[1], SEEDS[1]]
    assert not torch.equal(a.teacher.response_encoder[0].weight, b.teacher.response_encoder[0].weight)
    assert not torch.equal(a.teacher.identity_query[0].weight, b.teacher.identity_query[0].weight)
    assert not torch.equal(a.student.student.body[0].weight, b.student.student.body[0].weight)
    for seed, label in zip(SEEDS, ("full_t0115_seed1", "full_t0115_seed2"), strict=True):
        reference = prior.make_model(device, label)
        assert equal_state(models[seed, seed].state_dict(), reference.state_dict())
    for model in models.values():
        torch.testing.assert_close(model.matrix, torch.eye(192, device=device), atol=0, rtol=0)
        assert abs(float(model.log_temperature.exp()) - .115) < 1e-7
    tiny = core.tiny_fit(fit)
    a.teacher.requires_grad_(False)
    with torch.no_grad(): keys, _ = core.teacher_outputs(a, tiny)
    loss, _ = prior.student_terms(a, tiny, keys, torch.arange(len(keys), device=device))
    loss.backward()
    assert all(p.grad is None for p in a.teacher.parameters())
    assert core.grad_norm(a.student.parameters()) > 0 and core.grad_norm([a.matrix]) > 0
    return {"teacher_student_seed_controls_independent": True,
            "diagonal_initial_states_identical_to_previous_factory": True,
            "temperature_and_metric_initialization_identical": True,
            "teacher_frozen_in_student_training": True,
            "student_and_metric_receive_gradients": True,
            "old_predictor_supervision": False}


@torch.no_grad()
def teacher_diagnostics(model, fit):
    model.eval()
    keys, pred_z = core.teacher_outputs(model, fit)
    c = fit["memory"]
    logits = keys @ keys.T / .1
    logits.fill_diagonal_(-torch.inf)
    weights = logits.softmax(1)
    retr = weights @ c
    return {"fit_loo_coefficient_corr": float(base.rowcorr_t(retr, c).mean()),
            "direct_standardized_coefficient_mse": float(F.mse_loss(pred_z, (c-fit["mean"])/fit["std"])),
            "direct_gene_mse": float(F.mse_loss((pred_z*fit["std"]+fit["mean"]) @ fit["decoder"].T, fit["matched"])),
            "mean_key_vector_norm": float(keys.mean(0).norm()),
            "effective_donors": float((-(weights*weights.clamp_min(1e-30).log()).sum(1)).exp().mean())}, keys


def train_teacher(model, fit, folder, seed):
    folder.mkdir(parents=True)
    torch.save(cpu(model.teacher.state_dict()), folder / "initial_state.pt")
    opt = torch.optim.AdamW(model.teacher.parameters(), lr=.001, weight_decay=.0001, fused=True)
    c, mean, std = (fit[k] for k in ("memory", "mean", "std"))
    target = (c-mean)/std
    generator = torch.Generator(device=c.device).manual_seed(prior.SEED + 91)
    states, history, diagnostics = {}, [], {}
    for epoch in range(1, 31):
        model.eval()
        with torch.no_grad(): bank, _ = core.teacher_outputs(model, fit)
        model.train()
        order = torch.randperm(len(c), generator=generator, device=c.device)
        sums = np.zeros(4)
        for start in range(0, len(c), 128):
            idx = order[start:start+128]
            keys, pred_z = model.teacher(fit["identity"][idx], fit["bag"][idx], fit["mask"][idx])
            logits = ((keys @ bank.T)/.1).scatter(1, idx[:, None], -torch.inf)
            retr = logits.softmax(1) @ c
            parts = (F.mse_loss(pred_z, target[idx]),
                     F.mse_loss((pred_z*std+mean) @ fit["decoder"].T, fit["matched"][idx]),
                     F.mse_loss((retr-mean)/std, target[idx]),
                     .2*(1-base.rowcorr_t(retr, c[idx]).mean()))
            loss = sum(parts)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.teacher.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            sums += len(idx)*np.array([float(v.detach()) for v in parts])
        if epoch == 1 or epoch % 5 == 0:
            diag, keys = teacher_diagnostics(model, fit)
            row = dict(seed=seed, epoch=epoch, minibatch_loss_parts=(sums/len(c)).tolist(), **diag)
            history.append(row); emit("TEACHER", row)
            if epoch in TEACHER_EPOCHS:
                states[epoch] = copy.deepcopy(cpu(model.teacher.state_dict()))
                diagnostics[epoch] = diag
                torch.save({"state_dict": states[epoch], "seed": seed, "epoch": epoch}, folder/f"epoch{epoch}.pt")
                np.save(folder/f"keys_epoch{epoch}.npy", keys.cpu().numpy())
    write(folder/"training.json", {"seed": seed, "history": history,
          "fixed_checkpoints": list(TEACHER_EPOCHS), "checkpoint_selection": "None; compare both fixed checkpoints",
          "historical_teacher_loaded": False})
    return states, diagnostics


@torch.no_grad()
def evaluate(model, fit, context, graph, truth, shifts, decoder):
    metrics, predictions, keys = core.evaluate(model, fit, context, graph, truth, shifts, decoder)
    tensor_keys = torch.as_tensor(keys, device=fit["memory"].device)
    loss, parts = prior.student_terms(model, fit, tensor_keys, torch.arange(len(keys), device=tensor_keys.device))
    metrics.update({"fit_loss": float(loss), **{"fit_"+k: float(v) for k, v in parts.items()}})
    metrics["metric_geometry_deviation"] = float(model.proximity().sqrt())
    return metrics, predictions, keys


def save(out, model, opt, fit, context, graph, truth, shifts, decoder, arm, epoch, rows, records):
    name = f"{arm}_student{epoch}"
    path = "checkpoints/"+name+".pt"
    torch.save({"state_dict": cpu(model.state_dict()), "optimizer": cpu(opt.state_dict()),
                "config": ARMS[arm], "arm": arm, "student_epoch": epoch}, out/path)
    metrics, predictions, keys = evaluate(model, fit, context, graph, truth, shifts, decoder)
    for split, value in predictions.items():
        np.savez_compressed(out/"predictions"/(name+"_"+split+".npz"), **value)
    config = ARMS[arm]
    expected = np.load(out/"teachers"/str(config["teacher_seed"])/f'keys_epoch{config["teacher_epoch"]}.npy')
    np.testing.assert_array_equal(keys, expected)
    row = dict(config=name, arm=arm, student_epoch=epoch, active_models=1, **config, **metrics)
    rows.append(row); records.append(dict(config=name, path=path, sha256=sha(out/path)))
    emit("CHECKPOINT", row)


def factorial_summary(rows, epoch):
    selected = [r for r in rows if r["student_epoch"] == epoch]
    lookup = {(r["teacher_seed"], r["teacher_epoch"], r["student_seed"]): r for r in selected}
    effects = {}
    for metric in ("hold_PD", "tune_PD", "fit_student_coeff", "fit_alignment"):
        student = [dict(teacher_seed=t, teacher_epoch=e,
                        difference=lookup[t, e, SEEDS[1]][metric]-lookup[t, e, SEEDS[0]][metric])
                   for t in SEEDS for e in TEACHER_EPOCHS]
        teacher = [dict(teacher_epoch=e, student_seed=s,
                        difference=lookup[SEEDS[1], e, s][metric]-lookup[SEEDS[0], e, s][metric])
                   for e in TEACHER_EPOCHS for s in SEEDS]
        checkpoint = [dict(teacher_seed=t, student_seed=s,
                           difference=lookup[t, 30, s][metric]-lookup[t, 15, s][metric])
                      for t in SEEDS for s in SEEDS]
        effects[metric] = {"student_seed2_minus_seed1": student,
                           "teacher_seed2_minus_seed1": teacher,
                           "teacher_epoch30_minus_epoch15": checkpoint,
                           "mean_student_seed_effect": float(np.mean([r["difference"] for r in student])),
                           "mean_teacher_seed_effect": float(np.mean([r["difference"] for r in teacher])),
                           "mean_teacher_epoch_effect": float(np.mean([r["difference"] for r in checkpoint]))}
    return {"student_epoch": epoch, "rows": selected, "paired_effects": effects,
            "interpretation": "Descriptive effects for these two teacher and two student seeds only; not a population variance estimate"}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "predictions", "teachers"):(out/name).mkdir()
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device("cuda")
    fit, context, graph, truth, shifts, decoder = prior.load_inputs(out, device)
    checks = preflight(fit, device); write(out/"preflight.json", checks); emit("PREFLIGHT", checks)
    protocol = {"arms": ARMS, "teacher_epochs": [15,30], "student_epochs": 16,
        "primary_endpoint": "All eight runs at student epoch16, without HOLD-based checkpoint selection",
        "secondary_endpoint": "Matched student epoch8 and learning curves at4/8/12/16",
        "temperature_initial": .115, "metric_initial": "Identity192; all metric parameters learn",
        "teacher_shuffle_seed": prior.SEED+91, "student_shuffle_seed": prior.SEED+29,
        "student_lr": "0.001 epochs1-8,0.0003 epochs9-16; metric LR0.1 times student LR",
        "teacher_training": "Two fresh 30-epoch observed-FIT-response trajectories; retain fixed epochs15 and30",
        "student_training": "Eight fresh student/GNN/metric trajectories, with the corresponding same-run teacher frozen",
        "joint_updates": 0, "old_predictor_supervision": False,
        "training_splits": ["fit"], "HOLD_TUNE_used_to_select_checkpoint": False,
        "HOLD_previously_used_for_development": True, "ensembles_permitted": False,
        "fixed_inputs": "Same verified upstream inputs as fresh_response36367378440; no change to other model streams"}
    write(out/"protocol.json", protocol)
    states, teacher_stats = {}, {}
    for seed in SEEDS:
        teacher = make_model(device, seed, seed)
        states[seed], teacher_stats[seed] = train_teacher(teacher, fit, out/"teachers"/str(seed), seed)
        del teacher
    rows, records, history = [], [], []
    for arm, config in ARMS.items():
        t, e, s = (config[k] for k in ("teacher_seed", "teacher_epoch", "student_seed"))
        model = make_model(device, t, s)
        torch.save(cpu(model.state_dict()), out/("initial_"+arm+".pt"))
        model.teacher.load_state_dict(states[t][e]); model.teacher.requires_grad_(False)
        model.eval()
        with torch.no_grad(): keys, _ = core.teacher_outputs(model, fit)
        scorer = [p for n,p in model.named_parameters() if not n.startswith(("teacher.", "student."))]
        opt = torch.optim.AdamW([{"params": model.student.parameters(), "weight_decay": .0001},
                               {"params": scorer, "weight_decay": 0.}], lr=.001, fused=True)
        generator = torch.Generator(device=device).manual_seed(prior.SEED+29)
        save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,0,rows,records)
        for epoch in range(1,17):
            lr = .001 if epoch <= 8 else .0003
            opt.param_groups[0]["lr"] = lr; opt.param_groups[1]["lr"] = .1*lr
            model.train(); model.teacher.eval()
            order = torch.randperm(len(keys), generator=generator, device=device)
            total = 0.
            for start in range(0,len(order),128):
                idx = order[start:start+128]
                loss, _ = prior.student_terms(model,fit,keys,idx)
                opt.zero_grad(set_to_none=True); loss.backward()
                assert all(p.grad is None for p in model.teacher.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); opt.step()
                total += len(idx)*float(loss.detach())
            history.append(dict(arm=arm, epoch=epoch, minibatch_loss=total/len(keys), lr=lr))
            if epoch in STUDENT_EPOCHS:
                assert equal_state(cpu(model.teacher.state_dict()), states[t][e])
                save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,epoch,rows,records)
                write(out/"progress.json", dict(rows=rows, history=history))
        del model,opt
    # Reproduction anchors are checked after all training, never used as targets.
    reference = json.loads(Path("reports/fresh_narrow_20260927/results.json").read_text())
    anchors = []
    for t,e,s,label in [(123460,15,123460,"full_t0115_seed1"),(123461,30,123461,"full_t0115_seed2")]:
        for epoch in STUDENT_EPOCHS:
            current = next(r for r in rows if (r["teacher_seed"],r["teacher_epoch"],r["student_seed"],r["student_epoch"]) == (t,e,s,epoch))
            old = next(r for r in reference["rows"] if r["config"] == f"{label}_student{epoch}")
            err = max(abs(current[k]-old[k]) for k in ("hold_PD","tune_PD","temperature","metric_geometry_deviation"))
            assert err <= 1e-7, (current["config"],err)
            anchors.append(dict(config=current["config"], reference=old["config"], max_error=err))
    write(out/"anchor_verification.json", dict(verified=True, max_error=max(x["max_error"] for x in anchors), rows=anchors))
    result = dict(rows=rows, history=history, teacher_diagnostics=teacher_stats,
                  primary=factorial_summary(rows,16), secondary=factorial_summary(rows,8),
                  no_old_predictor_supervision=True, HOLD_used_for_checkpoint_selection=False)
    write(out/"results.json", result)
    write(out/"model_manifest.json", dict(checkpoints=records,
          files_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}))
    emit("COMPLETE", result["primary"])


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device("cuda")
    manifest = json.loads((out/"model_manifest.json").read_text())
    results = json.loads((out/"results.json").read_text())
    for name,digest in manifest["files_sha256"].items():assert sha(out/name)==digest,name
    fit,context,graph,truth,shifts,decoder = core.load_saved(out,device)
    errors = {}
    for arm,c in ARMS.items():
        model = make_model(device,c["teacher_seed"],c["student_seed"])
        initial = torch.load(out/("initial_"+arm+".pt"),map_location=device,weights_only=True)
        assert equal_state(model.state_dict(),initial)
    for record in manifest["checkpoints"]:
        payload = torch.load(out/record["path"],map_location=device,weights_only=True)
        c = payload["config"]
        model = make_model(device,c["teacher_seed"],c["student_seed"])
        model.load_state_dict(payload["state_dict"])
        metrics,predictions,keys = evaluate(model,fit,context,graph,truth,shifts,decoder)
        row = next(r for r in results["rows"] if r["config"]==record["config"])
        reference = np.load(out/"teachers"/str(c["teacher_seed"])/f'keys_epoch{c["teacher_epoch"]}.npy')
        errors[row["config"]+"/keys"] = float(np.abs(keys-reference).max())
        for field,value in metrics.items():errors[row["config"]+"/"+field]=abs(value-row[field])
        for split in ("tune","hold"):
            with np.load(out/"predictions"/(row["config"]+"_"+split+".npz"),allow_pickle=False) as z:
                for field,value in predictions[split].items():
                    errors[row["config"]+"/"+split+"/"+field]=float(np.abs(value-z[field]).max())
    assert max(errors.values()) <= 1e-6
    write(out/"runner_verification.json", dict(verified=True,fresh_process=True,
          fresh_initialization_verified=True,no_old_predictor_supervision=True,
          seed_isolation_verified=True, teacher_frozen_verified=True,
          model_count=len(manifest["checkpoints"]),max_error=max(errors.values()),errors=errors))
    emit("VERIFIED",dict(models=len(manifest["checkpoints"]),max_error=max(errors.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","verify"));parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();globals()[args.command](args.out)


if __name__ == "__main__":main()
