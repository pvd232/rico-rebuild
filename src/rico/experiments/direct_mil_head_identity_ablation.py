"""One-factor head-count and teacher identity-conditioning screen on the L4."""
from __future__ import annotations
import argparse, copy, json, os, platform, shutil, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_cell_input_ablation as prior
from rico.experiments import direct_mil_graph_probe as graph_module
from rico.experiments.clean_mil_frozen_teacher import PrivilegedTeacher
base,panel=prior.base,prior.panel
SEED=prior.SEED
keys_for=prior.keys_for
emit=prior.emit
GRAPH_ROOT=base.EXP/"graph_probe/36151406822-1"
GRAPH_HASH="83ff7d313f91ab03a0449ac84c564089006cc291520dc4b5f7718205f01e3049"
SPECS=(
    {"arm":"heads4_family64","heads":4,"descriptor":"family64"},
    {"arm":"heads1_family64","heads":1,"descriptor":"family64"},
    {"arm":"heads2_family64","heads":2,"descriptor":"family64"},
    {"arm":"heads8_family64","heads":8,"descriptor":"family64"},
    {"arm":"heads4_control64","heads":4,"descriptor":"control64"},
    {"arm":"heads4_ppi112","heads":4,"descriptor":"ppi112"},
    {"arm":"heads4_graph_genept64","heads":4,"descriptor":"graph_genept64"},
    {"arm":"heads4_none","heads":4,"descriptor":"none"},
)

class ConditionedTeacher(PrivilegedTeacher):
    def __init__(self, identity_dim, heads, no_identity=False):
        super().__init__(64,128)
        self.heads=heads
        self.no_identity=no_identity
        if heads!=4:
            # Same tensors, different partition into heads. This preserves the
            # exact initial Q/K/V/output projections and every other parameter.
            with torch.random.fork_rng(devices=[]):
                attention=nn.MultiheadAttention(128,heads,batch_first=True)
            attention.load_state_dict(self.cell_self_attn.state_dict())
            self.cell_self_attn=attention
        if identity_dim!=64:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED+7101)
                layer=nn.Linear(identity_dim,256)
            with torch.no_grad():layer.bias.copy_(self.identity_query[0].bias)
            self.identity_query[0]=layer
        if no_identity:
            # Zero the complete conditioning branch, including learned biases.
            # Retain parameters so the comparator has the same parameter count.
            self.identity_query.register_forward_hook(lambda module,inputs,output:output*0)

def standardized(values):
    fit=values["fit"]
    mean=fit.mean(0,keepdims=True);std=fit.std(0,keepdims=True)
    scale=np.where(std>1e-6,std,1.).astype(np.float32)
    return {s:((x-mean)/scale).astype(np.float32) for s,x in values.items()},mean,scale

def descriptors(source,data,out):
    result={"family64":source.identity,
        "none":{s:np.zeros_like(source.identity[s]) for s in panel.SPLITS},
        "ppi112":{s:data["legacy"][s][:,64:].cpu().numpy() for s in panel.SPLITS}}
    files={}
    ctrl_path=prior.ROOT/"stack/ctrl19_holdout.npz"
    with np.load(ctrl_path,allow_pickle=False) as z:
        raw={s:np.asarray(z["cluster_probability_"+s],np.float32) for s in panel.SPLITS}
        for s in panel.SPLITS:
            np.testing.assert_array_equal(z["perts_"+s].astype(str),source.perts[s])
            if raw[s].shape!=(len(source.perts[s]),64) or np.min(raw[s])<0:
                raise RuntimeError("Invalid Control64 probabilities")
            np.testing.assert_allclose(raw[s].sum(1),1,atol=1e-5)
    result["control64"],cm,cs=standardized(raw)
    files[str(ctrl_path)]=base.sha(ctrl_path)
    checkpoint=GRAPH_ROOT/"graph_text.pt"
    if base.sha(checkpoint)!=GRAPH_HASH:raise RuntimeError("Graph model hash mismatch")
    files[str(checkpoint)]=GRAPH_HASH
    manifest=panel.read_json(GRAPH_ROOT/"manifest.json")
    paths=[prior.ROOT/"stack/family64.npz",prior.ROOT/"sources/ppi_spectral.npz",
        base.PROD/"inputs/regenerated/gene_catalog.json",graph_module.TEXT]
    for path in paths:
        files[str(path)]=base.sha(path)
        if files[str(path)]!=manifest["files_sha256"][str(path)]:
            raise RuntimeError("Graph source hash mismatch: "+str(path))
    folder=out/"graph_assets";folder.mkdir()
    features={s:data["legacy"][s].cpu().numpy() for s in panel.SPLITS}
    graph,audit=graph_module.build_query_graph(features,source.perts,source.coeff["fit"],
        paths[0],paths[1],paths[2],paths[3],folder,data["device"])
    model=graph_module.GraphStudent(data["device"])
    model.load_state_dict(torch.load(checkpoint,map_location=data["device"],weights_only=False)["state_dict"])
    model.eval();captured=[];values={};errors={}
    hook=model.student.register_forward_pre_hook(lambda module,args:captured.append(args[0][:,176:].detach().clone()))
    with torch.no_grad():
        for s in panel.SPLITS:
            rows=torch.arange(len(source.perts[s]),device=data["device"])
            q=model(data["legacy"][s],graph[s],rows,use_text=True)
            values[s]=captured.pop().cpu().numpy()
            assert values[s].shape==(len(rows),64)
            if s!="fit":
                logits=panel.retrieval_logits(q,data["legacy"][s][:,:64],
                    data["legacy"]["fit"][:,:64],data["keys"])
                coeff=(F.softmax(logits,1)@data["memory"]).cpu().numpy()
                with np.load(GRAPH_ROOT/("graph_text_"+s+".npz"),allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["perts"].astype(str),source.perts[s])
                    errors[s]=float(np.max(np.abs(coeff-z["coefficients"])))
                    if errors[s]>1e-6:raise RuntimeError("Graph checkpoint replay failed")
    hook.remove()
    result["graph_genept64"],gm,gs=standardized(values)
    arrays={name+"_"+s:x for name,d in result.items() for s,x in d.items()}
    arrays.update({name+"_raw_"+s:x for name,d in (("control64",raw),("graph_genept64",values)) for s,x in d.items()})
    np.savez_compressed(out/"identity_descriptors.npz",**arrays,
        **{"perts_"+s:source.perts[s] for s in panel.SPLITS},
        control_mean=cm,control_scale=cs,graph_mean=gm,graph_scale=gs)
    metadata={"files_sha256":files,"graph_model_original_run":36151406822,
        "graph_original_selected_on_TUNE":panel.read_json(GRAPH_ROOT/"tune_freeze.json")["selected"],
        "graph_saved_prediction_replay_max_errors":errors,
        "graph_seed_policy":audit,"normalization":"Control64 and graph64 use FIT column means/std; Family64/PPI112 retain exact frozen scaling",
        "definitions":{"family64":"Frozen response-supervised Family64",
            "control64":"Predicted 64-cluster probability vector, including FIT in-sample predictions",
            "ppi112":"Exact final112 coordinates of frozen176 input: corrected PPI-union PCA112",
            "graph_genept64":"Learned root state appended by saved KNN/PPI/GNN+GenePT model, before its student",
            "none":"Complete identity embedding contribution is zero"},
        "limitation":"Teacher-conditioning-only test. Student descriptors and Family64 inference cosine remain. Frozen upstream FIT representations are not fully cross-fitted; no TUNE/HOLD response labels initialize graph seeds.",
        "dimensions":{name:d["fit"].shape[1] for name,d in result.items()}}
    base.write_json(out/"descriptor_manifest.json",metadata);emit("DESCRIPTORS",metadata)
    del model,graph,captured
    return result

@torch.no_grad()
def attention_diagnostic(model,source,device):
    n=16
    bag=torch.tensor(source.bags_fit[:n],device=device)
    mask=torch.tensor(source.masks_fit[:n],device=device)
    identity=torch.tensor(source.identity["fit"][:n],device=device)
    h=model.response_encoder(bag)+model.identity_query(identity)[:,None,:]
    _,weights=model.cell_self_attn(h,h,h,key_padding_mask=~mask,need_weights=True,average_attn_weights=False)
    valid=mask[:,None,:,None]&mask[:,None,None,:]
    weighted=weights*valid
    entropy=-(weights.clamp_min(1e-30).log()*weighted).sum(-1)
    normalized=entropy/mask.sum(1).float().log()[:,None,None]
    entropy_by_head=(normalized*mask[:,None,:]).sum((0,2))/mask.sum()
    flat=weighted.permute(1,0,2,3).flatten(1)
    unit=F.normalize(flat,dim=1);similarity=unit@unit.T
    mean=float(similarity[~torch.eye(len(unit),device=device,dtype=torch.bool)].mean()) if len(unit)>1 else None
    return {"FIT_bags":n,"heads":model.heads,"normalized_attention_entropy_by_head":entropy_by_head.cpu().tolist(),
        "attention_pattern_pairwise_cosine_mean":mean}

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
    meta["attention_diagnostic"]=attention_diagnostic(reloaded,source,device)
    base.write_json(folder/"teacher.json",meta)
    del reloaded,model,opt,bag,identity,mask,lagged
    torch.cuda.empty_cache()
    return keys,meta


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    if platform.node()!="mantra-rico-l4" or not torch.cuda.is_available():raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1);out=args.out;out.mkdir(parents=True,exist_ok=False)
    base.write_json(out/"protocol.json",{"specs":SPECS,"seed":SEED,"teacher_budget":40,"student_epochs":16,
        "teacher_selection":"Original FIT LOO rule, epochs1/5/10/...40",
        "selection":"TUNE ranks all arms and each subpanel before HOLD labels are opened",
        "head_parameters":"All initial weights exactly equal; only Q/K/V partition and scale change",
        "cell_input":"Original SVD64, same192-cell maximum and sampling",
        "scope":"One factor at a time: head count with Family64; identity source with4 heads",
        "student":"Frozen176 layout and original aligned loss/scorer; retrained16 epochs at same seed",
        "baseline_gate":"Fresh4-head teacher and student must reproduce cached teacher keys and canonical scores"})
    source,data=prior.prepare(out)
    identity=descriptors(source,data,out)
    rows=[]
    for spec in SPECS:
        arm=spec["arm"];desc=identity[spec["descriptor"]]
        teacher_source=replace(source,identity=desc)
        dim=desc["fit"].shape[1]
        factory=lambda unused,spec=spec,dim=dim:ConditionedTeacher(dim,spec["heads"],spec["descriptor"]=="none")
        torch.cuda.reset_peak_memory_stats()
        keys,meta=train_teacher(arm,source.bags_fit,teacher_source,out,data["device"],factory)
        if arm=="heads4_family64":
            expected=np.load(prior.CACHE/"teacher_keys.npy")
            error=float(np.max(np.abs(expected-keys)))
            if error>1e-6:raise RuntimeError("Fresh4-head teacher baseline drift: "+str(error))
            base.write_json(out/"baseline_teacher_replay.json",{"max_error":error,"verified":True})
        row=prior.student(arm,keys,data,out)
        row.update(spec,teacher_selected_epoch=meta["selected_epoch"],
            teacher_fit_LOO_coeff_corr=meta["fit_loo_coeff_rowcorr"],teacher_parameters=meta["parameter_count"])
        if arm=="heads4_family64" and abs(row["tune_PD"]-.34798872555138527)>2e-6:
            raise RuntimeError("Canonical baseline TUNE drift")
        rows.append(row);base.write_json(out/"progress.json",rows)
    selected=max(rows,key=lambda r:r["tune_PD"])["arm"]
    head_rows=[r for r in rows if r["descriptor"]=="family64"]
    identity_rows=[r for r in rows if r["heads"]==4]
    freeze={"selected":selected,"head_selected":max(head_rows,key=lambda r:r["tune_PD"])["arm"],
        "identity_selected":max(identity_rows,key=lambda r:r["tune_PD"])["arm"],"rows":rows,"HOLD_truth_opened":False}
    base.write_json(out/"tune_freeze.json",freeze)
    with np.load(source.scoring_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str),source.perts["hold"])
        truth=np.asarray(z["global_delta_hold"],np.float32)
    baseline=None
    for row in rows:
        with np.load(out/row["arm"]/"hold.npz",allow_pickle=False) as z:
            scores=panel.pearson_rows(z["gene_delta"],truth)
            row["hold_PD"]=float(panel.pearson_delta(z["gene_delta"],truth))
        if baseline is None:
            baseline=scores
            if abs(row["hold_PD"]-.574751385138619)>2e-6:raise RuntimeError("Canonical HOLD drift")
        diff=scores-baseline;rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        row["hold_delta_vs_baseline"]=float(diff.mean())
        row["tune_delta_vs_baseline"]=row["tune_PD"]-rows[0]["tune_PD"]
        row["paired_perturbation_bootstrap_ci95"]=np.quantile(means,[.025,.975]).tolist()
        base.write_json(out/row["arm"]/"result.json",row)
        emit("FINAL_ARM",{k:v for k,v in row.items() if k!="student_history"})
    summary={"selected_on_TUNE":selected,"head_selected":freeze["head_selected"],
        "identity_selected":freeze["identity_selected"],"rows":rows,
        "scope":"Single seed; confidence intervals cover perturbations, not seed/selection uncertainty"}
    base.write_json(out/"results.json",summary)
    errors={}
    for row in rows:
        arm=row["arm"];d=panel.read_json(out/arm/"student_verification.json")
        errors.update({arm+"/"+k:v for k,v in d.items()})
        errors[arm+"/teacher"]=panel.read_json(out/arm/"teacher.json")["saved_teacher_replay_max_error"]
    base.write_json(out/"runner_verification.json",{"verified":max(errors.values())<=1e-6,
        "max_error":max(errors.values()),"errors":errors,"canonical_hold_error":abs(rows[0]["hold_PD"]-.574751385138619)})
    emit("COMPLETE",{"selected_on_TUNE":selected,"out":str(out)})

if __name__=="__main__":main()
