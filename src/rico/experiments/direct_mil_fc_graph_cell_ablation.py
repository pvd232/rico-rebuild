"""F+C teacher: alternate graph PPI topology and cell-specific control inputs."""
from __future__ import annotations
import argparse, copy, platform, shutil
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_head_identity_ablation as heads
from rico.domain.transport_residuals import _load_control_state
prior,base,panel=heads.prior,heads.base,heads.panel
graphmod=heads.graph_module
SOURCE=base.EXP/"identity_combinations/36280189672-1"
FC_SOURCE=SOURCE/"heads4_combo_fc"
FC_TUNE=.34968700789299684
FC_HOLD=.5775650573789615
ARMS=("fc_baseline","fc_graph_spectral","fc_graph_ppi112","fc_control_cells","fc_response_control_cells")

class CellTeacher(heads.ConditionedTeacher):
    def __init__(self,cell_dim):
        super().__init__(128,4)
        if cell_dim!=64:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(prior.SEED+7001)
                layer=nn.Linear(cell_dim,256)
            with torch.no_grad():layer.bias.copy_(self.response_encoder[0].bias)
            self.response_encoder[0]=layer

def control_bags(source,out):
    state_path=base.STATE_ROOT/"control_state.npz"
    meta_path=base.STATE_ROOT/"control_state.json"
    state=_load_control_state(state_path,meta_path)
    root=prior.ROOT/"teacher1500/build_matched_control_residuals"
    summary=root/"matched_control_residuals/responses/matched_control_residuals.npz"
    metadata=panel.read_json(summary.with_suffix(".json"))
    if metadata["control_state_coefficients_sha256"]!=state.metadata.coefficients_sha256:
        raise RuntimeError("Per-cell state differs from matched-residual transport state")
    with np.load(summary,allow_pickle=False) as z:
        cell_ids=z["residual_cell_ids"].astype(str)
        labels=z["residual_cell_perturbation_labels"].astype(str)
        splits=z["residual_cell_split_labels"].astype(str)
    state_ids=state.cell_ids.astype(str)
    if len(set(state_ids.tolist()))!=len(state_ids):raise RuntimeError("Duplicate control-state cell IDs")
    by_id={cell:i for i,cell in enumerate(state_ids)}
    groups={}
    for i,(split,pert) in enumerate(zip(splits,labels,strict=True)):
        if split=="fit":groups.setdefault(pert,[]).append(i)
    width=state.coefficients.shape[1]
    raw=np.zeros((*source.masks_fit.shape,width),np.float32)
    selected=np.full(source.masks_fit.shape,-1,np.int64)
    selected_state=np.full(source.masks_fit.shape,-1,np.int64)
    for i,pert in enumerate(source.perts["fit"]):
        chosen=prior._select_even_rows(np.asarray(groups[pert],np.int64),192)
        n=len(chosen);np.testing.assert_array_equal(source.masks_fit[i],np.arange(192)<n)
        sr=np.asarray([by_id[cell] for cell in cell_ids[chosen]],np.int64)
        np.testing.assert_array_equal(state.split_labels[sr].astype(str),np.full(n,"fit"))
        np.testing.assert_array_equal(state.perturbation_labels[sr].astype(str),np.full(n,pert))
        raw[i,:n]=state.coefficients[sr]
        selected[i,:n]=chosen;selected_state[i,:n]=sr
    valid=raw[source.masks_fit]
    mean=valid.mean(0,keepdims=True);scale=np.maximum(valid.std(0,keepdims=True),1e-6)
    standardized=np.zeros_like(raw)
    standardized[source.masks_fit]=(valid-mean)/scale
    if not np.isfinite(standardized).all():raise RuntimeError("Invalid control cell input")
    np.savez_compressed(out/"cell_control_inputs.npz",raw=raw,standardized=standardized,
        mean=mean,scale=scale,selected_residual_rows=selected,selected_state_rows=selected_state,
        selected_cell_ids=cell_ids[selected.clip(min=0)],valid_mask=source.masks_fit,
        perts_fit=source.perts["fit"])
    diagnostics={"control_dimension":width,"selected_fit_cells":int(source.masks_fit.sum()),
        "exact_original_cell_selection":True,"same_state_as_transport":True,
        "normalization":"Column means/std over the selected FIT cells only; padding remains zero",
        "meaning":"Per-cell nonnegative control-program projection from observed FIT expression; not perturbation-level Control64 probabilities",
        "files_sha256":{str(p):base.sha(p) for p in (state_path,meta_path,summary)},
        "state_metadata":state.metadata.model_dump(mode="json"),
        "cell_input_dimensions":{"fc_baseline":64,"fc_control_cells":width,"fc_response_control_cells":64+width}}
    base.write_json(out/"cell_input_diagnostics.json",diagnostics)
    prior.emit("CELL_INPUTS",{k:v for k,v in diagnostics.items() if k!="state_metadata"})
    return standardized

@torch.no_grad()
def graph_predict(model,data,graph,split):
    model.eval();idx=torch.arange(len(data["legacy"][split]),device=data["device"])
    q=model(data["legacy"][split],graph[split],idx,use_text=True)
    z=data["legacy"][split][:,:64];zf=data["legacy"]["fit"][:,:64]
    result={"perts":data["perts"][split],"hgnc_ids":data["hgnc_ids"][split],
        "identity_z":z.cpu().numpy().astype(np.float32),"student_query":q.cpu().numpy().astype(np.float32)}
    for auxiliary,suffix in ((True,""),(False,"_q_only")):
        logits=panel.retrieval_logits(q,z,zf,data["keys"],auxiliary=auxiliary)
        coeff=(F.softmax(logits,1)@data["memory"]).cpu().numpy().astype(np.float32)
        result["coefficients"+suffix]=coeff
        result["gene_delta"+suffix]=np.asarray(coeff@data["decoder"].T+data["shifts"][split],np.float32)
    if not all(np.isfinite(result[k]).all() for k in panel.PREDICTION_FIELDS):raise RuntimeError("Nonfinite graph predictions")
    return result

def graph_student(arm,graph,data,out,initial_state):
    folder=out/arm;folder.mkdir()
    for name in ("teacher.pt","teacher_keys.npy","teacher.json"):
        shutil.copyfile(out/"fc_baseline"/name,folder/name)
    base.seed_all(prior.SEED+23);model=graphmod.GraphStudent(data["device"])
    for name,value in initial_state.items():torch.testing.assert_close(model.state_dict()[name].cpu(),value,rtol=0,atol=0)
    # Zero graph-input weights preserve the original initial student function.
    base.seed_all(prior.SEED+23);reference=prior.DirectMILStudent(176).to(data["device"])
    model.eval();reference.eval()
    with torch.no_grad():
        idx=torch.arange(32,device=data["device"])
        initial_error=float((model(data["legacy"]["fit"],graph["fit"],idx,use_text=True)-reference(data["legacy"]["fit"][idx])).abs().max())
    if initial_error>1e-6:raise RuntimeError("Graph initial function changed")
    del reference
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    generator=torch.Generator(device=data["device"]).manual_seed(prior.SEED+29)
    history=[]
    for epoch in range(1,17):
        model.train();order=torch.randperm(len(data["memory"]),generator=generator,device=data["device"]);losses=[]
        for start in range(0,len(order),128):
            idx=order[start:start+128]
            q=model(data["legacy"]["fit"],graph["fit"],idx,use_text=True)
            logits=panel.retrieval_logits(q,data["legacy"]["fit"][idx,:64],data["legacy"]["fit"][:,:64],data["keys"],self_idx=idx)
            pred=F.softmax(logits,1)@data["memory"]
            loss=F.mse_loss(pred,data["memory"][idx])+.2*(1-base.rowcorr_t(pred,data["memory"][idx]).mean())+(
                1-F.cosine_similarity(q,data["keys"][idx],dim=1).mean())
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite graph loss")
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch":epoch,"loss":float(np.mean(losses))})
    torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
        "epochs":16,"arm":arm,"use_text":True},folder/"student.pt")
    for split in ("tune","hold"):
        np.savez_compressed(folder/(split+".npz"),**graph_predict(model,data,graph,split))
    with np.load(folder/"tune.npz",allow_pickle=False) as z:
        tune=float(panel.pearson_delta(z["gene_delta"],data["truth_tune"]))
    reloaded=graphmod.GraphStudent(data["device"])
    reloaded.load_state_dict(torch.load(folder/"student.pt",map_location=data["device"],weights_only=True)["state_dict"])
    errors={}
    for split in ("tune","hold"):
        actual=graph_predict(reloaded,data,graph,split)
        with np.load(folder/(split+".npz"),allow_pickle=False) as z:
            for key in ("gene_delta","coefficients","student_query"):
                errors[split+"/"+key]=float(np.max(np.abs(actual[key]-z[key])))
    if max(errors.values())>1e-6:raise RuntimeError("Graph checkpoint replay failed")
    base.write_json(folder/"student_verification.json",errors)
    # Save the learned G representation for future conditioning comparisons.
    model.eval();captured=[];states={}
    hook=model.student.register_forward_pre_hook(lambda module,args:captured.append(args[0][:,176:].detach().cpu().numpy()))
    with torch.no_grad():
        for split in panel.SPLITS:
            idx=torch.arange(len(data["legacy"][split]),device=data["device"])
            model(data["legacy"][split],graph[split],idx,use_text=True)
            states[split]=captured.pop()
    hook.remove()
    np.savez_compressed(folder/"learned_graph64.npz",**states,**{"perts_"+s:data["perts"][s] for s in panel.SPLITS})
    result={"arm":arm,"tune_PD":tune,"student_epoch":16,"student_history":history,
        "student_sha256":base.sha(folder/"student.pt"),"teacher_keys_sha256":base.sha(folder/"teacher_keys.npy"),
        "initial_function_max_error":initial_error,"student_parameters":sum(p.numel() for p in model.parameters()),
        "graph_alpha":float(torch.sigmoid(model.alpha_logit).detach()),
        "graph_message_update_norm":float((model.msg.weight-torch.eye(64,device=data["device"])).norm().detach()),
        "graph_text_weight_norm":float(model.text_projection.weight.norm().detach())}
    base.write_json(folder/"result.json",result);prior.emit("GRAPH_TUNE",{k:v for k,v in result.items() if k!="student_history"})
    del model,reloaded,optimizer;torch.cuda.empty_cache()
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    if platform.node()!="mantra-rico-l4" or not torch.cuda.is_available():raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1);out=args.out;out.mkdir(parents=True,exist_ok=False)
    base.write_json(out/"protocol.json",{"arms":ARMS,"seed":prior.SEED,"teacher_identity":"F+C,128->256->128",
        "cell_default":"Response64","heads":4,"teacher_epochs":40,"teacher_selection":"Original FIT LOO rule",
        "student_epochs":16,"graph_student_input":"Original176 + learned graph64; graph and student trained jointly",
        "graph_change":"Same cosine top4/power.35/two-step operator; substitute exact frozen PPI112 node vectors for spectral-PPI vectors",
        "graph_matching":"Identical graph/student initial state, batches and aligned objective; both use fixed F+C teacher keys",
        "cell_change":"Control-program coefficients per selected FIT cell, alone or appended to response64",
        "selection":"Freeze TUNE ranking before opening HOLD truth; earlier HOLD has been seen",
        "scope":"Two separate ablations; graph-student and cell-control changes are not combined"})
    source,data=prior.prepare(out)
    frozen=panel.read_json(Path("reports/identity_combinations_20260926/descriptor_manifest.json"))
    descriptor_path=SOURCE/"identity_descriptors.npz"
    if base.sha(descriptor_path)!=frozen["source_sha256"]:raise RuntimeError("Descriptor archive drift")
    with np.load(descriptor_path,allow_pickle=False) as z:
        fc={}
        for split in panel.SPLITS:
            np.testing.assert_array_equal(z["perts_"+split].astype(str),source.perts[split])
            np.testing.assert_array_equal(z["family64_"+split],source.identity[split])
            np.testing.assert_array_equal(z["ppi112_"+split],data["legacy"][split][:,64:].cpu().numpy())
            fc[split]=np.concatenate((z["family64_"+split],z["control64_"+split]),1).astype(np.float32)
    fc_source=replace(source,identity=fc)
    np.savez_compressed(out/"fc_identity.npz",**fc,**{"perts_"+s:source.perts[s] for s in panel.SPLITS})
    shutil.copyfile(SOURCE/"cloud_results.ref.json",out/"source_cloud.ref.json")
    folder=out/"fc_baseline";folder.mkdir()
    saved=panel.read_json(FC_SOURCE/"result.json")
    for name in ("teacher.pt","teacher_keys.npy","teacher.json"):
        shutil.copyfile(FC_SOURCE/name,folder/name)
    if base.sha(folder/"teacher_keys.npy")!=saved["teacher_keys_sha256"]:raise RuntimeError("F+C key hash drift")
    keys=np.load(folder/"teacher_keys.npy")
    teacher=CellTeacher(64).to(data["device"])
    teacher.load_state_dict(torch.load(folder/"teacher.pt",map_location=data["device"],weights_only=True)["state_dict"]);teacher.eval()
    with torch.no_grad():
        replay=heads.keys_for(teacher,torch.tensor(fc["fit"],device=data["device"]),
            torch.tensor(source.bags_fit,device=data["device"]),torch.tensor(source.masks_fit,device=data["device"]))
    errors={"fc_teacher":float(np.max(np.abs(replay.cpu().numpy()-keys)))}
    if errors["fc_teacher"]>1e-6:raise RuntimeError("F+C teacher replay drift")
    del teacher,replay
    baseline=prior.student("fc_baseline",keys,data,out)
    if abs(baseline["tune_PD"]-FC_TUNE)>2e-6:raise RuntimeError("F+C TUNE parity failed")
    rows=[baseline]
    data_fc=dict(data,keys=F.normalize(torch.tensor(keys,device=data["device"]),dim=1))
    # Build both topologies with the shared audited graph construction.
    graph_root=out/"graphs";graph_root.mkdir()
    feature={s:data["legacy"][s].cpu().numpy() for s in panel.SPLITS}
    old_manifest=panel.read_json(heads.GRAPH_ROOT/"manifest.json")
    paths=[prior.ROOT/"stack/family64.npz",prior.ROOT/"sources/ppi_spectral.npz",
        base.PROD/"inputs/regenerated/gene_catalog.json",graphmod.TEXT]
    for path in paths:
        if base.sha(path)!=old_manifest["files_sha256"][str(path)]:raise RuntimeError("Graph source drift")
    graph_data={};graph_audit={};nodes={}
    for name in ("spectral","ppi112"):
        dest=graph_root/name;dest.mkdir()
        alternative=None if name=="spectral" else {s:feature[s][:,64:] for s in panel.SPLITS}
        g,audit=graphmod.build_query_graph(feature,source.perts,source.coeff["fit"],*paths,dest,data["device"],
            ppi_features_by_split=alternative)
        graph_data[name]=g;graph_audit[name]=audit
        torch.save({s:{k:v.cpu() for k,v in d.items()} for s,d in g.items()},dest/"graph_tensors.pt")
        with np.load(dest/"graph_topology_and_donors.npz",allow_pickle=False) as z:
            nodes[name]={k:np.array(z[k]) for k in z.files}
        if name=="spectral":
            with np.load(heads.GRAPH_ROOT/"graph_topology_and_donors.npz",allow_pickle=False) as original:
                for key,value in nodes[name].items():
                    np.testing.assert_array_equal(value,original[key])
    overlap={}
    for split in panel.SPLITS:
        old=nodes["spectral"]["nodes_"+split][:,1:5];new=nodes["ppi112"]["nodes_"+split][:,1:5]
        shared=(old[:,:,None]==new[:,None,:]).any(2).sum(1)
        overlap[split]={"mean_shared_neighbors_of4":float(shared.mean()),
            "fraction_roots_with_identical_neighbor_sets":float((shared==4).mean())}
    base.write_json(out/"graph_topology_comparison.json",{"old_topology_reproduced_exactly":True,
        "ppi112_dimension":112,"neighbor_overlap":overlap,"audit":graph_audit,
        "source_files_sha256":{str(p):base.sha(p) for p in paths}})
    base.seed_all(prior.SEED+23);initial=graphmod.GraphStudent(data["device"])
    initial_state={k:v.detach().cpu().clone() for k,v in initial.state_dict().items()};del initial
    for name in ("spectral","ppi112"):
        rows.append(graph_student("fc_graph_"+name,graph_data[name],data_fc,out,initial_state))
    del graph_data,initial_state;torch.cuda.empty_cache()
    # Keep the graph absent in the cell-input comparisons.
    control=control_bags(source,out)
    inputs={"fc_control_cells":control,
        "fc_response_control_cells":np.concatenate((source.bags_fit,control),axis=2)}
    for arm,bag in inputs.items():
        teacher_source=replace(fc_source,bags_fit=bag);dim=bag.shape[-1]
        keys,meta=heads.train_teacher(arm,bag,teacher_source,out,data["device"],
            lambda unused,dim=dim:CellTeacher(dim),allow_response_input_change=True)
        row=prior.student(arm,keys,data,out)
        row.update(cell_input_dim=dim,teacher_selected_epoch=meta["selected_epoch"],
            teacher_fit_LOO_coeff_corr=meta["fit_loo_coeff_rowcorr"],teacher_parameters=meta["parameter_count"])
        rows.append(row);errors[arm+"/teacher"]=meta["saved_teacher_replay_max_error"]
    selected=max(rows,key=lambda r:r["tune_PD"])["arm"]
    base.write_json(out/"tune_freeze.json",{"selected":selected,"rows":rows,"HOLD_truth_opened_in_this_run":False,"prior_HOLD_seen":True})
    with np.load(source.scoring_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str),source.perts["hold"])
        truth=np.asarray(z["global_delta_hold"],np.float32)
    reference=None;hold_rows={}
    for row in rows:
        with np.load(out/row["arm"]/"hold.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["perts"].astype(str),source.perts["hold"])
            scores=panel.pearson_rows(z["gene_delta"],truth)
            row["hold_PD"]=float(panel.pearson_delta(z["gene_delta"],truth))
        if reference is None:reference=scores
        hold_rows[row["arm"]]=scores
        diff=scores-reference;rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        row["hold_delta_vs_FC"]=float(diff.mean());row["tune_delta_vs_FC"]=row["tune_PD"]-baseline["tune_PD"]
        row["paired_perturbation_bootstrap_ci95"]=np.quantile(means,[.025,.975]).tolist()
        base.write_json(out/row["arm"]/"result.json",row)
        prior.emit("FINAL_ARM",{k:v for k,v in row.items() if k!="student_history"})
        for k,value in panel.read_json(out/row["arm"]/"student_verification.json").items():errors[row["arm"]+"/"+k]=value
    by={r["arm"]:r for r in rows}
    diff=hold_rows["fc_graph_ppi112"]-hold_rows["fc_graph_spectral"];rng=np.random.default_rng(98721)
    means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
    graph_comparison={"tune_delta":by["fc_graph_ppi112"]["tune_PD"]-by["fc_graph_spectral"]["tune_PD"],
        "hold_delta":float(diff.mean()),"paired_bootstrap_ci95":np.quantile(means,[.025,.975]).tolist()}
    canonical_error=abs(baseline["hold_PD"]-FC_HOLD)
    if canonical_error>2e-6 or max(errors.values())>1e-6:raise RuntimeError("Final numerical verification failed")
    base.write_json(out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),
        "errors":errors,"canonical_hold_error":canonical_error,"baseline":"F+C","baseline_HOLD":FC_HOLD})
    base.write_json(out/"results.json",{"selected_on_TUNE":selected,"rows":rows,
        "ppi112_vs_spectral":graph_comparison,"scope":"One seed; prior HOLD seen; graph and cell changes tested separately"})
    prior.emit("COMPLETE",{"out":str(out),"selected_on_TUNE":selected,"ppi112_vs_spectral":graph_comparison})

if __name__=="__main__":main()
