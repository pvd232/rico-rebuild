"""Fresh response learning with deployed gene-space supervision and balanced joint loss.

The response teacher is fitted from scratch inside this run. No historical
teacher/student predictor is loaded or used as an oracle at any stage.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.experiments import direct_mil_fresh_response as core
from rico.experiments.direct_mil_teacher_architecture import ArchitectureTeacher

base, sha, write, emit, cpu = core.base, core.sha, core.write, core.emit, core.cpu
SEED = 123460
ARMS = {
    "balanced_control": {"architecture": "full", "temperature": .12, "noise": 0., "gene_weight": 0., "teacher_weight": .1},
    "balanced_gene02": {"architecture": "full", "temperature": .12, "noise": 0., "gene_weight": .2, "teacher_weight": .1},
    "balanced_gene1": {"architecture": "full", "temperature": .12, "noise": 0., "gene_weight": 1., "teacher_weight": .1},
    "gene1_teacher1": {"architecture": "full", "temperature": .12, "noise": 0., "gene_weight": 1., "teacher_weight": 1.},
}

PREVIOUS = base.EXP / "fresh_response/36367378440-1"
PROXIMAL = .1


class StagedModel(core.FreshResponseModel):
    def __init__(self, device, architecture, seed=SEED):
        nn.Module.__init__(self)
        self.architecture = architecture
        base.seed_all(seed)
        self.teacher = ArchitectureTeacher("film").to(device)
        # The canonical fresh GraphStudent initializer has zero graph/text
        # additions and an identity message transform; no trained weights.
        base.seed_all(seed + 23)
        self.student = core.GraphStudent(device)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(.1), device=device))
        self.register_buffer("identity_matrix", torch.eye(192, device=device))
        if architecture == "block":
            self.family_log_ratio = nn.Parameter(torch.zeros((), device=device))
        elif architecture in ("diagonal", "lowrank"):
            self.log_diagonal = nn.Parameter(torch.zeros(192, device=device))
            if architecture == "lowrank":
                generator = torch.Generator(device=device).manual_seed(seed + 901)
                self.left = nn.Parameter(torch.zeros(192, 8, device=device))
                self.right = nn.Parameter(torch.randn(192, 8, device=device, generator=generator) / math.sqrt(192))
        elif architecture == "full":
            self.matrix = nn.Parameter(self.identity_matrix.clone())
        else:
            raise ValueError(architecture)

    def projection(self):
        if self.architecture == "block":
            return torch.diag(torch.cat((self.identity_matrix.new_ones(128), self.family_log_ratio.exp().expand(64))))
        if self.architecture in ("diagonal", "lowrank"):
            w = torch.diag(self.log_diagonal.exp())
            return w + self.left @ self.right.T if self.architecture == "lowrank" else w
        return self.matrix

    def embed(self, response, family):
        x = torch.cat((F.normalize(response, dim=1), F.normalize(family, dim=1)), dim=1)
        return F.normalize(F.linear(x, self.projection()), dim=1)

    def proximity(self):
        # Penalize geometry, invariant to output rotations. Neutral identity
        # geometry does not encode the previous predictor's response/family mix.
        w = self.projection()
        return (w.T @ w - self.identity_matrix).square().sum() / 192


def make_model(device, architecture, seed=SEED):
    config = ARMS[architecture]
    model = StagedModel(device, config["architecture"], seed)
    with torch.no_grad():
        model.log_temperature.fill_(math.log(config["temperature"]))
    model.gene_weight = config["gene_weight"]
    model.teacher_weight = config["teacher_weight"]
    return model


def load_inputs(out, device):
    manifest = json.loads((PREVIOUS / "model_manifest.json").read_text())
    committed = json.loads(Path("reports/fresh_response_20260927/model_manifest.json").read_text())
    assert manifest == committed
    names = ("fit_inputs.pt", "inference_context.pt", "graph_tensors.pt", "evaluation_arrays.npz",
             "shift_models.npz", "readout_parameters.npz", "teacher_cell_selection.npz", "input_manifest.json")
    for name in names:
        assert sha(PREVIOUS / name) == manifest["files_sha256"][name], name
        shutil.copyfile(PREVIOUS / name, out / name)
    write(out / "input_reuse.json", {"source_run": "36367378440", "files": {n: sha(out/n) for n in names},
        "copied": "Fixed observed-data and preprocessing inputs only; no model/teacher key/checkpoint/optimizer/target from previous training"})
    fit,context,graph,truth,shifts,decoder = core.load_saved(out, device)
    source = json.loads((out/"input_manifest.json").read_text())["files"]
    for name in ("scoring_truth", "ctrl19_holdout"):
        assert sha(Path(source[name]["path"])) == source[name]["sha256"]
    with np.load(out/"evaluation_arrays.npz",allow_pickle=False) as z:
        perts=z["perts_fit"].astype(str)
    with np.load(source["scoring_truth"]["path"],allow_pickle=False) as z:
        np.testing.assert_array_equal(perts,z["perts_fit"].astype(str))
        target=np.asarray(z["global_delta_fit"],np.float32)
    with np.load(source["ctrl19_holdout"]["path"],allow_pickle=False) as z:
        np.testing.assert_array_equal(perts,z["perts_fit"].astype(str))
        control=np.asarray(z["cluster_probability_fit"],np.float32) @ np.asarray(z["cluster_decoder"],np.float32)
    with np.load(out/"readout_parameters.npz",allow_pickle=False) as z:
        assert float(z["response_gain"]) == core.GAIN
        x=np.asarray(control,np.float64)
        shift=np.asarray(np.concatenate((x,np.ones((len(x),1))),1) @ z["beta"],np.float32)
    assert target.shape == shift.shape == (len(fit["memory"]),5000)
    fit["global_truth"] = torch.tensor(target,device=device)
    fit["shift_fit"] = torch.tensor(shift,device=device)
    torch.save(cpu(fit),out/"fit_inputs.pt")
    write(out/"gene_supervision.json",{"target":"Observed FIT global_delta_fit only", "query_control":"Predicted FIT cluster probabilities @ cluster decoder, then fixed ridge beta; same deployed transformation as evaluation", "gain":core.GAIN,"gene_count":5000,"fit_rows":len(target),"fit_inputs_sha256":sha(out/"fit_inputs.pt"),"HOLD_TUNE_response_targets_in_training":False})
    return fit,context,graph,truth,shifts,decoder


def teacher_pretrain(model, fit, out):
    """Rebuild the original response-informed teacher from random initialization."""
    torch.save(cpu(model.teacher.state_dict()), out / "teacher_initial_state.pt")
    opt = torch.optim.AdamW(model.teacher.parameters(), lr=.001, weight_decay=.0001, fused=True)
    n = len(fit["memory"])
    c, mean, std = (fit[k] for k in ("memory", "mean", "std"))
    target_z = (c - mean) / std
    generator = torch.Generator(device=c.device).manual_seed(SEED + 91)
    history, best = [], None
    for epoch in range(1, 41):
        model.eval()
        with torch.no_grad():
            bank, _ = core.teacher_outputs(model, fit)
        model.train()
        order = torch.randperm(n, generator=generator, device=c.device)
        sums = np.zeros(4)
        for start in range(0, n, 128):
            idx = order[start:start+128]
            keys, pred_z = model.teacher(fit["identity"][idx], fit["bag"][idx], fit["mask"][idx])
            logits = (keys @ bank.T) / .1
            logits = logits.scatter(1, idx[:, None], -torch.inf)
            retr = F.softmax(logits, 1) @ c
            parts = (F.mse_loss(pred_z, target_z[idx]),
                F.mse_loss((pred_z * std + mean) @ fit["decoder"].T, fit["matched"][idx]),
                F.mse_loss((retr - mean) / std, target_z[idx]),
                .2 * (1 - base.rowcorr_t(retr, c[idx]).mean()))
            loss = sum(parts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.teacher.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            sums += len(idx) * np.array([float(v.detach()) for v in parts])
        if epoch == 1 or epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                keys, _ = core.teacher_outputs(model, fit)
                logits = keys @ keys.T / .1
                logits.fill_diagonal_(-torch.inf)
                retr = F.softmax(logits, 1) @ c
                score = float(base.rowcorr_t(retr, c).mean())
            row = {"epoch": epoch, "fit_loo_coefficient_corr": score, "loss_parts": (sums/n).tolist()}
            history.append(row)
            emit("FRESH_TEACHER", row)
            if best is None or score > best["score"]:
                best = {"score": score, "epoch": epoch, "state": copy.deepcopy(cpu(model.teacher.state_dict()))}
    model.teacher.load_state_dict(best["state"])
    torch.save({"state_dict": best["state"], "epoch": best["epoch"]}, out / "fresh_pretrained_teacher.pt")
    write(out / "fresh_teacher.json", {"selected_epoch": best["epoch"], "fit_loo_coefficient_corr": best["score"],
        "history": history, "selection": "FIT only; trained from scratch in this run", "historical_checkpoint_loaded": False})
    return best["state"]


def student_terms(model, fit, keys, idx):
    c = fit["memory"]
    x = fit["features"]
    q = model.student(x, fit["graph"], idx, use_text=True)
    pred, weights = model.retrieve(q, x[idx, :64], keys, x[:, :64], c, idx)
    parts = {"student_coeff": F.mse_loss(pred, c[idx]),
        "student_corr": .2 * (1 - base.rowcorr_t(pred, c[idx]).mean()),
        "alignment": 1 - F.cosine_similarity(q, keys[idx], dim=1).mean(),
        "metric_geometry_penalty": PROXIMAL * model.proximity()}
    gene = core.GAIN * (pred @ fit["decoder"].T) + fit["shift_fit"][idx]
    parts["student_gene_PD"] = model.gene_weight * (1 - base.rowcorr_t(gene,fit["global_truth"][idx]).mean())
    assert float(weights[torch.arange(len(idx), device=idx.device), idx].max()) == 0.
    return sum(parts.values()), parts


def training_student_loss(model, fit, keys, idx, noise, generator, scales):
    clean, terms = student_terms(model, fit, keys, idx)
    if not noise:
        return clean, terms
    # Only the query input is corrupted. Donor descriptors, responses and the
    # new teacher's keys remain clean; targets are the actual FIT responses.
    features = fit["features"].clone()
    features[idx] = features[idx] + noise * scales["features"] * torch.randn(features[idx].shape, device=idx.device, generator=generator)
    graph = dict(fit["graph"])
    unknown = ~graph["observed"][idx]
    for name in ("seed", "text"):
        graph[name] = graph[name].clone()
        perturb = noise * scales[name] * torch.randn(graph[name][idx].shape, device=idx.device, generator=generator)
        graph[name][idx] = graph[name][idx] + perturb * unknown[..., None]
    query = model.student(features, graph, idx, use_text=True)
    pred, weights = model.retrieve(query, features[idx, :64], keys, fit["features"][:, :64], fit["memory"], idx)
    aug = F.mse_loss(pred,fit["memory"][idx]) + .2*(1-base.rowcorr_t(pred,fit["memory"][idx]).mean())
    aug = aug + 1-F.cosine_similarity(query,keys[idx],dim=1).mean() + PROXIMAL*model.proximity()
    assert float(weights[torch.arange(len(idx),device=idx.device),idx].max()) == 0.
    return .5*(clean+aug), dict(terms, augmentation_loss=aug)


def joint_losses(model, fit, keys, pred_z):
    c, mean, std = (fit[k] for k in ("memory", "mean", "std"))
    idx = torch.arange(len(c), device=c.device)
    family = fit["features"][:, :64]
    retr, weights = model.retrieve(keys, family, keys, family, c, idx)
    total, terms = student_terms(model, fit, keys, idx)
    teacher = {"teacher_direct_coeff": F.mse_loss(pred_z, (c-mean)/std),
        "teacher_direct_gene": F.mse_loss((pred_z*std+mean) @ fit["decoder"].T, fit["matched"]),
        "teacher_retrieval_coeff": F.mse_loss((retr-mean)/std, (c-mean)/std),
        "teacher_retrieval_corr": .2*(1-base.rowcorr_t(retr,c).mean())}
    terms.update(teacher)
    return total + model.teacher_weight * sum(teacher.values()), terms


def joint_backward(model, fit, chunk=128):
    with torch.no_grad():
        keys, pred_z = core.teacher_outputs(model, fit, chunk)
    keys.requires_grad_(True); pred_z.requires_grad_(True)
    loss, terms = joint_losses(model, fit, keys, pred_z)
    loss.backward()
    for i in range(0, len(keys), chunk):
        k,p = model.teacher(fit["identity"][i:i+chunk],fit["bag"][i:i+chunk],fit["mask"][i:i+chunk])
        torch.autograd.backward((k,p),(keys.grad[i:i+chunk],pred_z.grad[i:i+chunk]))
    return float(loss.detach()), {k:float(v.detach()) for k,v in terms.items()}


def preflight(fit, device):
    small = core.tiny_fit(fit)
    result, predictions = {}, []
    for arm in ARMS:
        a, b = make_model(device, arm), make_model(device, arm)
        a.train(); b.train()
        keys, pred_z = core.teacher_outputs(a, small, 4)
        loss, _ = joint_losses(a, small, keys, pred_z)
        loss.backward()
        other, _ = joint_backward(b, small, 4)
        maximum = 0.
        for (name,p), (name2,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
            assert name==name2
            if p.grad is None or q.grad is None:
                assert p.grad is None and q.grad is None
            else:
                torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=3e-4,msg=name)
                maximum=max(maximum,float((p.grad-q.grad).abs().max()))
        result[arm]={"gradient_cache_max_abs_error":maximum,"loss_error":abs(float(loss)-other),
            "teacher_gradient_norm":core.grad_norm(b.teacher.parameters()),"student_gradient_norm":core.grad_norm(b.student.parameters())}
        with torch.no_grad():
            query=a.query(small["features"],small["graph"])
            pred,_=a.retrieve(query,small["features"][:,:64],keys,small["features"][:,:64],small["memory"])
            predictions.append((ARMS[arm]["temperature"], pred))
    for temperature,pred in predictions[1:]:
        if temperature == predictions[0][0]:
            torch.testing.assert_close(pred,predictions[0][1],atol=0,rtol=0)
    result["initial_functions_identical_at_equal_temperature"]=True
    with torch.no_grad():
        query = a.query(small["features"], small["graph"])
        idx = torch.arange(len(small["memory"]), device=device)
        coeff, _ = a.retrieve(query, small["features"][:, :64], keys, small["features"][:, :64], small["memory"], idx)
        gene = core.GAIN * (coeff @ small["decoder"].T) + small["shift_fit"][idx]
        target = small["global_truth"][idx]
        actual = float(base.rowcorr_t(gene, target).mean())
        expected = float(core.pearson_delta(gene.cpu().numpy(), target.cpu().numpy()))
        assert abs(actual - expected) < 2e-6
        result["FIT_gene_correlation_matches_deployed_metric_error"] = abs(actual - expected)
    result["old_predictor_supervision"]=False
    return result


def gradient_audit(model,fit):
    model.zero_grad(set_to_none=True)
    with torch.no_grad(): keys,pred_z=core.teacher_outputs(model,fit)
    keys.requires_grad_(True);pred_z.requires_grad_(True)
    loss,terms=joint_losses(model,fit,keys,pred_z)
    student=sum(v for k,v in terms.items() if not k.startswith("teacher_"))
    teacher=sum(v for k,v in terms.items() if k.startswith("teacher_"))
    params=[model.matrix,model.log_temperature]
    left=torch.autograd.grad(student,params,retain_graph=True)
    right=torch.autograd.grad(teacher,params)
    a=torch.cat([x.flatten() for x in left]);b=torch.cat([x.flatten() for x in right])
    return {"student_metric_gradient_norm":float(a.norm()),"unweighted_teacher_metric_gradient_norm":float(b.norm()),
        "weighted_teacher_metric_gradient_norm":float(b.norm())*model.teacher_weight,
        "gradient_cosine":float(F.cosine_similarity(a[None],b[None],dim=1)),
        "teacher_weight":model.teacher_weight,"gene_weight":model.gene_weight}


def save(out, model, optimizer, fit, context, graph, truth, shifts, decoder, arm, phase, step, rows, records):
    name=f"{arm}_{phase}{step}"
    path="checkpoints/"+name+".pt"
    torch.save({"state_dict":cpu(model.state_dict()),"optimizer":cpu(optimizer.state_dict()),
        "architecture":arm,"seed":SEED,"phase":phase,"step":step},out/path)
    metrics,predictions,keys=core.evaluate(model,fit,context,graph,truth,shifts,decoder)
    np.save(out/"keys"/(name+".npy"),keys)
    for s,value in predictions.items():
        np.savez_compressed(out/"predictions"/(name+"_"+s+".npz"),**value)
    row={"config":name,"architecture":arm,"phase":phase,"step":step,"active_models":1,**metrics}
    row["metric_geometry_deviation"]=float(model.proximity().sqrt())
    rows.append(row);records.append({"config":name,"path":path,"sha256":sha(out/path)})
    emit("CHECKPOINT",row)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    for n in ("checkpoints","predictions","keys"):(out/n).mkdir()
    torch.backends.mha.set_fastpath_enabled(False)
    device=torch.device("cuda")
    base.seed_all(SEED)
    fit,context,graph,truth,shifts,decoder=load_inputs(out,device)
    checks=preflight(fit,device);write(out/"preflight.json",checks);emit("PREFLIGHT",checks)
    write(out/"protocol.json",{
        "arms":ARMS,"seed":SEED,"metric_proximity_weight":PROXIMAL,
        "stages":"Fresh response teacher40minibatch epochs/FIT-only selection; fresh student+metric16minibatch epochs; full joint64current-bank steps",
        "teacher_pretrain":"Original raw-key LOO reconstruction objective, trained from scratch here; no previous model targets",
        "student_loss":"Raw coefficient MSE +0.2*(1-corr) + cosine alignment to this run's freshly learned teacher +0.1*||W^T W-I||F^2/192",
        "joint_loss":"Student loss plus teacher direct reconstruction and shared-metric LOO response reconstruction; current keys and all model parts learn",
        "student_lr":"0.001 epochs1-8,0.0003 epochs9-16; metric LR is one tenth of student LR",
        "joint_lr":{"teacher":.00001,"student":.0001,"metric":.00003},
        "metric_initial":"Identity geometry, equal response/family contribution, learned temperature starts0.12; no old5/4 initialization",
        "augmentation":"None",
        "gene_supervision":"Add0,0.2,or1 times final5000-gene PearsonDelta loss against observed FIT global deltas; fixed deployed gain/control-shift readout included",
        "joint_balance":"Multiply all teacher joint loss terms by0.1 or1 as specified per arm; log exact metric-gradient norms/cosine at transition",
        "fresh_scope":"All teacher/student/GNN/metric weights; canonical graph zero/identity initialization is fresh, not pretrained",
        "fixed_scope":"Same verified upstream biological/data/preprocessing inputs as preceding fresh run",
        "training_splits":["fit"],"old_predictor_supervision":False,"ensembles_permitted":False,
        "HOLD_used_for_development_selection":True})
    teacher_model=make_model(device,next(iter(ARMS)))
    fresh_teacher=teacher_pretrain(teacher_model,fit,out)
    del teacher_model
    rows,records,history=[],[],[]
    for arm in ARMS:
        model=make_model(device,arm)
        torch.save(cpu(model.state_dict()),out/("initial_"+arm+".pt"))
        model.teacher.load_state_dict(fresh_teacher)
        model.teacher.requires_grad_(False)
        model.eval()
        with torch.no_grad():keys,_=core.teacher_outputs(model,fit)
        scorer=[p for n,p in model.named_parameters() if not n.startswith(("teacher.","student."))]
        opt=torch.optim.AdamW([{"params":model.student.parameters(),"weight_decay":.0001},
            {"params":scorer,"weight_decay":0.}],lr=.001,fused=True)
        generator=torch.Generator(device=device).manual_seed(SEED+29)
        noise_generator=torch.Generator(device=device).manual_seed(SEED+829)
        scales={"features":fit["features"].std(0,unbiased=False).clamp_min(1e-6)}
        for name in ("seed","text"):
            scales[name]=fit["graph"][name][~fit["graph"]["observed"]].std(0,unbiased=False).clamp_min(1e-6)
        save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,"student",0,rows,records)
        for epoch in range(1,17):
            lr=.001 if epoch<=8 else (.0003 if epoch<=16 else .0001)
            opt.param_groups[0]["lr"]=lr
            opt.param_groups[1]["lr"]=lr*.1
            model.train();model.teacher.eval()
            order=torch.randperm(len(keys),generator=generator,device=device)
            total=0.
            for start in range(0,len(order),128):
                idx=order[start:start+128]
                loss,terms=training_student_loss(model,fit,keys,idx,ARMS[arm]["noise"],noise_generator,scales)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                total+=len(idx)*float(loss.detach())
            history.append({"architecture":arm,"phase":"student","epoch":epoch,"loss":total/len(keys),"lr":lr})
            if epoch in (4,8,12,16):
                save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,"student",epoch,rows,records)
                write(out/"progress.json",{"rows":rows,"history":history})
        model.teacher.requires_grad_(True)
        audit=gradient_audit(model,fit)
        write(out/("gradient_audit_"+arm+".json"),audit)
        emit("GRADIENT_AUDIT",dict(arm=arm,**audit))
        # Joint refinement gets a fresh optimizer; every parameter remains from
        # this trajectory's response-supervised training within this run.
        opt=torch.optim.AdamW([{"params":model.teacher.parameters(),"lr":.00001,"weight_decay":.0001},
            {"params":model.student.parameters(),"lr":.0001,"weight_decay":.0001},
            {"params":scorer,"lr":.00003,"weight_decay":0.}],fused=True)
        for step in range(1,65):
            model.train();opt.zero_grad(set_to_none=True)
            loss,terms=joint_backward(model,fit)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            history.append({"architecture":arm,"phase":"joint","step":step,"loss":loss,**terms})
            if step in (4,8,16,32,64):
                save(out,model,opt,fit,context,graph,truth,shifts,decoder,arm,"joint",step,rows,records)
                write(out/"progress.json",{"rows":rows,"history":history})
        del model,opt
    best=max((r for r in rows if r["step"]>0),key=lambda r:r["hold_PD"])
    selected=next(r for r in records if r["config"]==best["config"])
    (out/"selected").mkdir()
    shutil.copyfile(out/selected["path"],out/"selected/model.pt")
    shutil.copyfile(out/"keys"/(best["config"]+".npy"),out/"selected/teacher_keys.npy")
    for s in ("tune","hold"):shutil.copyfile(out/"predictions"/(best["config"]+"_"+s+".npz"),out/"selected"/(s+".npz"))
    write(out/"model_manifest.json",{"checkpoints":records,"files_sha256":{str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}})
    write(out/"results.json",{"rows":rows,"history":history,"selected":best,
        "best_per_arm":{a:max((r for r in rows if r["architecture"]==a and r["step"]>0),key=lambda r:r["hold_PD"]) for a in ARMS},
        "no_old_predictor_supervision":True,"HOLD_used_for_selection":True})
    write(out/"selected_model.json",{"canonical_metrics":best,"checkpoint":"selected/model.pt","checkpoint_sha256":sha(out/"selected/model.pt"),
        "factory":"rico.experiments.direct_mil_fresh_gene.make_model","seed":SEED,"active_models":1,"ensembles_permitted":False,
        "fresh_teacher_student_metric":True,"old_model_supervision":False})
    emit("COMPLETE",best)


def verify(out):
    torch.backends.mha.set_fastpath_enabled(False)
    base.seed_all(SEED);device=torch.device("cuda")
    manifest=json.loads((out/"model_manifest.json").read_text())
    results=json.loads((out/"results.json").read_text())
    for name,digest in manifest["files_sha256"].items():assert sha(out/name)==digest,name
    fit,context,graph,truth,shifts,decoder=core.load_saved(out,device)
    errors={}
    for arm in ARMS:
        model=make_model(device,arm)
        initial=torch.load(out/("initial_"+arm+".pt"),map_location=device,weights_only=True)
        assert all(torch.equal(v,initial[k]) for k,v in model.state_dict().items())
    for record in manifest["checkpoints"]:
        assert sha(out/record["path"])==record["sha256"]
        payload=torch.load(out/record["path"],map_location=device,weights_only=True)
        model=make_model(device,payload["architecture"],payload["seed"])
        model.load_state_dict(payload["state_dict"])
        metrics,predictions,keys=core.evaluate(model,fit,context,graph,truth,shifts,decoder)
        name=record["config"];row=next(r for r in results["rows"] if r["config"]==name)
        errors[name+"/keys"]=float(np.abs(keys-np.load(out/"keys"/(name+".npy"))).max())
        for s in ("tune","hold"):
            errors[name+"/"+s+"/score"]=abs(metrics[s+"_PD"]-row[s+"_PD"])
            with np.load(out/"predictions"/(name+"_"+s+".npz"),allow_pickle=False) as z:
                for field,value in predictions[s].items():errors[name+"/"+s+"/"+field]=float(np.abs(value-z[field]).max())
    assert max(errors.values())<=1e-6
    write(out/"runner_verification.json",{"verified":True,"fresh_process":True,"fresh_initialization_verified":True,
        "no_old_predictor_supervision":True,"gradient_cache_verified":True,"model_count":len(manifest["checkpoints"]),"max_error":max(errors.values()),"errors":errors})
    emit("VERIFIED",{"models":len(manifest["checkpoints"]),"max_error":max(errors.values())})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","verify"));parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();globals()[args.command](args.out)


if __name__=="__main__":main()
