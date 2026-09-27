"""Replace standalone PPI112 plus old G with one graph representation."""
from __future__ import annotations
import argparse,platform,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_fc_graph_cell_ablation as upstream
heads,prior,base,panel,graphmod=upstream.heads,upstream.prior,upstream.base,upstream.panel,upstream.graphmod
graph_predict=upstream.graph_predict
PREVIOUS=base.EXP/"fc_graph_cell_ablation/36281523593-1"
ARMS=("fc_baseline","fc_graph_spectral","fc_graph_ppi112","fc_merged_spectral","fc_merged_ppi112")

class UnifiedGraphStudent(graphmod.GraphStudent):
    """The only direct descriptor is F64; G64 is the sole graph input."""
    def __init__(self,device):
        super().__init__(device)
        old=self.student.body[0]
        with torch.random.fork_rng(devices=[]):
            layer=nn.Linear(128,old.out_features).to(device)
        with torch.no_grad():
            layer.weight.copy_(torch.cat((old.weight[:,:64],old.weight[:,176:]),1))
            layer.bias.copy_(old.bias)
        self.student.body[0]=layer

    def forward(self,x,graph,idx,*,use_text):
        return super().forward(x[:,:64],graph,idx,use_text=use_text)

    @torch.no_grad()
    def direct_ppi_bypass_error(self,x,graph):
        self.eval();idx=torch.arange(min(32,len(x)),device=x.device)
        original=self(x,graph,idx,use_text=True)
        changed=x.clone();changed[:,64:]=0.
        return float((original-self(changed,graph,idx,use_text=True)).abs().max())

def graph_student(arm,graph,data,out,initial_state):
    folder=out/arm;folder.mkdir()
    for name in ("teacher.pt","teacher_keys.npy","teacher.json"):
        shutil.copyfile(out/"fc_baseline"/name,folder/name)
    base.seed_all(prior.SEED+23);model=UnifiedGraphStudent(data["device"])
    for name,value in initial_state.items():torch.testing.assert_close(model.state_dict()[name].cpu(),value,rtol=0,atol=0)
    # Zero graph-input weights preserve the family-only initial student function.
    base.seed_all(prior.SEED+23);reference=prior.DirectMILStudent(176).to(data["device"])
    model.eval();reference.eval()
    with torch.no_grad():
        idx=torch.arange(32,device=data["device"])
        reference_x=data["legacy"]["fit"][idx].clone();reference_x[:,64:]=0.
        initial_error=float((model(data["legacy"]["fit"],graph["fit"],idx,use_text=True)-reference(reference_x)).abs().max())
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
    reloaded=UnifiedGraphStudent(data["device"])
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
    hook=model.student.register_forward_pre_hook(lambda module,args:captured.append(args[0][:,64:].detach().cpu().numpy()))
    with torch.no_grad():
        for split in panel.SPLITS:
            idx=torch.arange(len(data["legacy"][split]),device=data["device"])
            model(data["legacy"][split],graph[split],idx,use_text=True)
            states[split]=captured.pop()
    hook.remove()
    np.savez_compressed(folder/"learned_graph64.npz",**states,**{"perts_"+s:data["perts"][s] for s in panel.SPLITS})
    bypass_error=model.direct_ppi_bypass_error(data["legacy"]["fit"],graph["fit"])
    if bypass_error!=0:raise RuntimeError("Standalone PPI input still active")
    result={"direct_ppi_bypass_max_error":bypass_error,"arm":arm,"tune_PD":tune,"student_epoch":16,"student_history":history,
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
    base.write_json(out/"protocol.json",{"seed":prior.SEED,"student_epochs":16,"new_arms":2,
        "interpretation":"Merged G replaces both the direct PPI112 block and the previous G in the predictor",
        "global_predictor_input":"Family64 + one G64 =128; standalone PPI112 removed",
        "new_G":"Same KNN-PPI-GNN/GenePT operator; topology and weights from frozen PPI112",
        "matched_comparator":"Same128 input and initial tensors with original spectral-PPI G",
        "teacher":"Frozen F+C teacher, response64, four heads; G absent from F+C teacher",
        "cell_conditioning":"Separate existing comparisons retain their original spectral-PPI G",
        "selection":"Rank TUNE before opening HOLD in this run; prior HOLD already seen",
        "unchanged":"Raw FIT memory, decoder, control shift, aligned loss/scorer, batches and16 epochs"})
    source,data=prior.prepare(out)
    copied=[]
    for arm in ARMS[:3]:
        shutil.copytree(PREVIOUS/arm,out/arm)
        original=panel.read_json(out/arm/"result.json")
        if base.sha(out/arm/"student.pt")!=original["student_sha256"]:raise RuntimeError("Reference checkpoint drift")
        row={k:v for k,v in original.items() if k not in ("hold_PD","hold_delta_vs_FC","paired_perturbation_bootstrap_ci95")}
        row["reused"]=True;copied.append(row)
    keys=np.load(out/"fc_baseline/teacher_keys.npy")
    data=dict(data,keys=F.normalize(torch.tensor(keys,device=data["device"]),dim=1))
    errors={}
    plain=prior.DirectMILStudent(176).to(data["device"])
    plain.load_state_dict(torch.load(out/"fc_baseline/student.pt",map_location=data["device"],weights_only=True)["state_dict"])
    for split in ("tune","hold"):
        pred=panel.predict(plain,"aligned_legacy",data,split)
        with np.load(out/"fc_baseline"/(split+".npz"),allow_pickle=False) as z:
            for key in ("gene_delta","coefficients","student_query"):
                errors["fc_baseline/"+split+"/"+key]=float(np.max(np.abs(pred[key]-z[key])))
    del plain
    graph={};receipts={}
    for kind in ("spectral","ppi112"):
        src=PREVIOUS/"graphs"/kind;dest=out/"graphs"/kind;dest.parent.mkdir(exist_ok=True)
        shutil.copytree(src,dest)
        graph[kind]=torch.load(dest/"graph_tensors.pt",map_location=data["device"],weights_only=True)
        receipts[kind]={"graph_tensors_sha256":base.sha(dest/"graph_tensors.pt"),
            "topology_sha256":base.sha(dest/"graph_topology_and_donors.npz")}
        old=graphmod.GraphStudent(data["device"])
        old.load_state_dict(torch.load(out/("fc_graph_"+kind)/"student.pt",map_location=data["device"],weights_only=True)["state_dict"])
        for split in ("tune","hold"):
            pred=graph_predict(old,data,graph[kind],split)
            with np.load(out/("fc_graph_"+kind)/(split+".npz"),allow_pickle=False) as z:
                for key in ("gene_delta","coefficients","student_query"):
                    errors["fc_graph_"+kind+"/"+split+"/"+key]=float(np.max(np.abs(pred[key]-z[key])))
        del old
    if max(errors.values())>1e-6:raise RuntimeError("Reference replay drift")
    for name in ("cloud_results.ref.json","graph_topology_comparison.json","cell_input_diagnostics.json"):
        shutil.copyfile(PREVIOUS/name,out/("upstream_"+name))
    cell_ref=base.EXP/"identity_combinations/36280189672-1/heads4_combo_fcg/result.json"
    base.write_json(out/"cell_conditioning_reference.json",{"source":str(cell_ref),
        "result":panel.read_json(cell_ref),
        "scope":"Separate F+C+G teacher-conditioning reference, still original spectral-PPI G; not used by the F+C global-graph arms",
        "global_graph_swap_applied_to_cell_reference":False})
    base.write_json(out/"routing_manifest.json",{"active_forward":{
        "fc_merged_spectral":{"student":["Family64","G_spectral64"],"raw_PPI112_direct":False,"teacher":["Family64","Control64"]},
        "fc_merged_ppi112":{"student":["Family64","G_ppi11264"],"raw_PPI112_direct":False,"old_G_direct":False,"teacher":["Family64","Control64"]}},
        "teacher_response_input":"Original response64","cell_reference_G":"Original spectral-PPI graph",
        "graph_assets":receipts})
    base.seed_all(prior.SEED+23);initial=UnifiedGraphStudent(data["device"])
    state={k:v.detach().cpu().clone() for k,v in initial.state_dict().items()};del initial
    rows=copied
    for kind in ("spectral","ppi112"):
        arm="fc_merged_"+kind
        row=graph_student(arm,graph[kind],data,out,state)
        row.update(reused=False,student_input="Family64+G64",student_input_dim=128,standalone_ppi112_input=False)
        rows.append(row)
    selected=max(rows,key=lambda r:r["tune_PD"])["arm"]
    base.write_json(out/"tune_freeze.json",{"selected":selected,"rows":rows,
        "HOLD_truth_opened_in_this_run":False,"prior_HOLD_seen":True})
    with np.load(source.scoring_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str),source.perts["hold"])
        truth=np.asarray(z["global_delta_hold"],np.float32)
    scores_by={};reference=None
    for row in rows:
        with np.load(out/row["arm"]/"hold.npz",allow_pickle=False) as z:
            scores=panel.pearson_rows(z["gene_delta"],truth)
            row["hold_PD"]=float(panel.pearson_delta(z["gene_delta"],truth))
        scores_by[row["arm"]]=scores
        if reference is None:reference=scores
        diff=scores-reference;rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        row["hold_delta_vs_FC"]=float(diff.mean())
        row["tune_delta_vs_FC"]=row["tune_PD"]-rows[0]["tune_PD"]
        row["paired_perturbation_bootstrap_ci95"]=np.quantile(means,[.025,.975]).tolist()
        base.write_json(out/row["arm"]/"result.json",row)
        prior.emit("FINAL_ARM",{k:v for k,v in row.items() if k!="student_history"})
        for k,value in panel.read_json(out/row["arm"]/"student_verification.json").items():
            errors[row["arm"]+"/"+k]=value
    comparisons=[];by={r["arm"]:r for r in rows}
    for a,b in (("fc_merged_spectral","fc_merged_ppi112"),("fc_graph_ppi112","fc_merged_ppi112"),("fc_graph_spectral","fc_merged_spectral")):
        diff=scores_by[b]-scores_by[a];rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        comparisons.append({"from":a,"to":b,"tune_delta":by[b]["tune_PD"]-by[a]["tune_PD"],
            "hold_delta":float(diff.mean()),"paired_bootstrap_ci95":np.quantile(means,[.025,.975]).tolist()})
    canonical=abs(rows[0]["hold_PD"]-upstream.FC_HOLD)
    if canonical>2e-6 or max(errors.values())>1e-6:raise RuntimeError("Final verification failed")
    base.write_json(out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),"errors":errors,
        "canonical_hold_error":canonical,"baseline":"F+C","baseline_HOLD":upstream.FC_HOLD})
    base.write_json(out/"results.json",{"selected_on_TUNE":selected,"rows":rows,"comparisons":comparisons,
        "scope":"Global predictor input replacement; two new matched arms, separate unchanged spectral-G cell reference; one seed"})
    prior.emit("COMPLETE",{"out":str(out),"selected_on_TUNE":selected})

if __name__=="__main__":main()
