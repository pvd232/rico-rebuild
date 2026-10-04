"""Export frozen runtime inputs and evaluate separately verified runtime outputs."""
import argparse,copy,json,os,shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_learning as learning
from rico.experiments.archive import direct_mil_gap_frozen as frozen
from rico.experiments.archive import direct_mil_gap_readout as ro
panel,base=gap.panel,gap.base
def main(args):
    current=gap.context(args)
    source=gap.ROOT/"36273471442-1"
    source_rows=panel.read_json(source/"results.json")
    if args.phase=="export":
        gap.replay(argparse.Namespace(out=args.out/"baseline"),current)
        spec=panel.read_json("configs/direct_mil_gap_key_closure.json")[0]
        data=learning.data_for(spec,args,current)
        arrays={**{"features_"+s:data["student_features"][s].cpu().numpy() for s in ro.SPLITS},
            **{"family_"+s:data["similarity"][s].cpu().numpy() for s in ro.SPLITS},
            **{"target_"+s:data["targets"][s].cpu().numpy() for s in ("fit","tune")},
            **{"shift_"+s:data["shifts"][s] for s in ("tune","hold")},
            "teacher_raw":data["teacher_raw"].cpu().numpy(),"teacher_tune":data["teacher_tune"].cpu().numpy(),
            "current_memory":data["memory"].cpu().numpy(),"decoder":data["decoder"],"truth_tune":data["truth_tune"],
            "raw_memory":ro.field("historical_coefficients.npz","C_fit").astype(np.float32)}
        np.savez_compressed(args.out/"inputs.npz",**arrays)
        shutil.copyfile(ro.ROOT/"historical_initial.pt",args.out/"initial.pt")
        base.write_json(args.out/"protocol.json",{"arms":["runtime_control","runtime_old_numpy_memory","runtime_old_torch_cuda"],
            "interventions":["standalone implementation parity gate","NumPy1.26.4 memory only, current PyTorch","PyTorch2.10+CUDA12.9 with old NumPy memory"],
            "old_runtime_python":"3.11 compatibility environment; historical report listed Python3.13 with NumPy1.26.4",
            "selection":"greatest current-surface TUNE PD over fixed 8/16/32/48/64/80/96 curve; no HOLD selection",
            "historical_diagnostic":True,"HOLD_response_truth_access_before_freeze":False,
            "input_artifact_hashes":data["hashes"],"export_sha256":base.sha(args.out/"inputs.npz"),
            "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
        return
    with np.load(args.out/"inputs.npz",allow_pickle=False) as z:inputs=dict(z)
    rows=[];predictions={}
    for arm in ("runtime_control","runtime_old_numpy_memory","runtime_old_torch_cuda"):
        env=panel.read_json(args.out/arm/"environment.json")
        if not panel.read_json(args.out/arm/"verification.json")["verified"]:raise RuntimeError("Runtime replay missing")
        for epoch in learning.EPOCHS:
            folder=args.out/arm/str(epoch);pred={s:dict(np.load(folder/(s+".npz"),allow_pickle=False)) for s in ro.SPLITS}
            row=copy.deepcopy(next(r for r in source_rows if r["epoch"]==epoch))
            collapse={}
            for name in ("student_query","identity_z"):
                value=torch.tensor(pred["fit"][name],device="cuda");unit=F.normalize(value,dim=1);n=len(value)
                e=torch.linalg.svdvals(value-value.mean(0)).square()
                collapse[name]={"dimension":value.shape[1],"centered_stable_rank":float(e.sum()/e.max()),
                    "pairwise_cosine_mean":float((unit.sum(0).square().sum()-n)/(n*(n-1)))}
            diag={s:frozen.retrieval_stats(torch.tensor(pred[s]["weights"],device="cuda"),torch.tensor(pred[s]["family_logits"],device="cuda"),
                torch.tensor(pred[s]["response_logits"],device="cuda"),s) for s in ro.SPLITS}
            row.update(arm=arm,checkpoint=str(folder/"model.pt"),checkpoint_sha256=base.sha(folder/"model.pt"),
                hold_prediction_sha256=base.sha(folder/"hold.npz"),source_commit=os.environ["GITHUB_SHA"],github_run_id=os.environ["GITHUB_RUN_ID"],
                changed_components=row["changed_components"]+[arm],runtime=env,tune_PD=float(panel.pearson_delta(pred["tune"]["gene_delta"],inputs["truth_tune"])),
                coefficient_row_correlation={s:float(panel.pearson_rows(pred[s]["coefficients"],inputs["target_"+s]).mean()) for s in ("fit","tune")},
                teacher_alignment_fit=float(F.cosine_similarity(torch.tensor(pred["fit"]["student_query"]),torch.tensor(inputs["teacher_raw"]),dim=1).mean()),
                teacher_alignment_tune=float(F.cosine_similarity(torch.tensor(pred["tune"]["student_query"]),torch.tensor(inputs["teacher_tune"]),dim=1).mean()),
                collapse=collapse,retrieval=diag,history=panel.read_json(folder/"history.json"))
            row["input_artifact_hashes"].update({"runtime_inputs":base.sha(args.out/"inputs.npz")})
            if arm!="runtime_control":row["input_artifact_hashes"]["runtime_memory"]=base.sha(args.out/"old_numpy_memory.npy")
            rows.append(row);predictions[arm,epoch]=pred["hold"]
    selected={arm:max((r for r in rows if r["arm"]==arm),key=lambda r:r["tune_PD"])["epoch"] for arm in {r["arm"] for r in rows}}
    base.write_json(args.out/"tune_freeze.json",{"selected_epochs":selected,"HOLD_response_truth_access_before_freeze":False,
        "hold_prediction_hashes":{f"{r['arm']}@{r['epoch']}":r["hold_prediction_sha256"] for r in rows}})
    with np.load(current["scoring"],allow_pickle=False) as z:truth=z["global_delta_hold"].astype(np.float32)
    for r in rows:
        p=predictions[r["arm"],r["epoch"]];pd=float(panel.pearson_delta(p["gene_delta"],truth))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,query_only_hold_PD=float(panel.pearson_delta(p["gene_delta_q_only"],truth)),
            delta_hold=pd-gap.CURRENT,recovered_fraction=(pd-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT),selected=r["epoch"]==selected[r["arm"]])
        print("RUNTIME_HOLD",r["arm"],r["epoch"],r["tune_PD"],pd,r["selected"],flush=True)
    base.write_json(args.out/"results.json",rows)
    base.write_json(args.out/"runner_verification.json",{"verified":True,"runtime_fresh_replays":{a:panel.read_json(args.out/a/"verification.json") for a in selected},
        "standalone_implementation_parameter_error":panel.read_json(args.out/"runtime_control/implementation_parity.json"),
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["export","evaluate"]);p.add_argument("--out",type=Path,required=True);main(p.parse_args())

