"""Three-seed confirmation of the preselected response-only reconstruction."""
from __future__ import annotations
import argparse
import json
import os
import shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_response_population as p

PARENT = p.gap.ROOT / "36291627460-1"
NAMES = ("CURRENT", "rebuilt_basis_frozen_student", "rebuilt_basis_retrained")
SEEDS = (123460, 123461, 123462)


def context():
    assert p.panel.read_json(PARENT/"runner_verification.json")["max_absolute_error"] == 0.
    assert p.panel.read_json(PARENT/"tune_freeze.json")["selected_arm"] == "rebuilt_basis_retrained"
    _, current, truth = p.load_current(argparse.Namespace(out=PARENT))
    arrays = p.readout.load(PARENT/"response_targets.npz")
    assert p.base.sha(PARENT/"response_targets.npz") == p.panel.read_json(PARENT/"response_build.json")["target_file_sha256"]
    return current, truth, arrays


def train(data, seed, name):
    model = p.gap.pinned.initialize("baseline", seed, data["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=p.base.LR, weight_decay=p.base.WD, fused=True)
    rng = torch.Generator(device="cuda").manual_seed(seed+29)
    history = []
    for epoch in range(1,17):
        model.train()
        order = torch.randperm(len(data["memory"]), generator=rng, device="cuda")
        for start in range(0,len(order),p.base.BATCH):
            loss = p.learning.terms(model,data,"fit",{},order[start:start+p.base.BATCH])[0]
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),p.base.GRAD_CLIP,error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            row = {"epoch":epoch,**{s:p.numeric_terms(p.learning.terms(model,data,s,{})) for s in ("fit","tune")}}
        history.append(row)
        print("CONFIRM_EPOCH",json.dumps({"arm":name,"seed":seed,**row}),flush=True)
    return model,history


def run(out):
    p.readout.guard();out.mkdir(parents=True,exist_ok=False)
    current,truth,arrays=context()
    parent_rows={r["arm"]:r for r in p.panel.read_json(PARENT/"results.json")}
    records=[];parity={}
    for name in NAMES:
        records.append({**parent_rows[name],"prediction_directory":str(PARENT/"arms"/name),"reused_from_run":"36291627460"})
    for seed in SEEDS[1:]:
        immutable,source=p.gap.load_model(seed,current)
        baseline_data=p.arm_data(current,arrays,p.ARMS[0])
        model,_=train(baseline_data,seed,"TRAINING_PARITY_ONLY")
        parity[str(seed)]=max(float((v-immutable.state_dict()[k]).abs().max()) for k,v in model.state_dict().items())
        assert parity[str(seed)]<=1e-7
        for name in NAMES:
            template=parent_rows[name];spec=template["spec"]
            data=p.arm_data(current,arrays,spec)
            model,history=train(data,seed,name) if spec[-1] else (immutable,[])
            folder=out/"arms"/str(seed)/name;folder.mkdir(parents=True)
            if spec[-1]:
                torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"seed":seed,"epoch":16,"spec":spec},folder/"model.pt")
            else: shutil.copyfile(source/"model.pt",folder/"model.pt")
            pred,diag=p.predict(model,data)
            for s in p.SPLITS:p.readout.save(folder/(s+".npz"),**pred[s])
            with torch.no_grad():
                losses={s:p.numeric_terms(p.learning.terms(model,data,s,{})) for s in ("fit","tune")}
            row={k:v for k,v in template.items() if k not in ("step02_hold_PD","step03_hold_PD","query_only_hold_PD",
                 "original_current_truth_hold_PD","delta_hold_vs_adopted_baseline","recovered_fraction_remaining",
                 "delta_hold_vs_original_0574751","selected_by_TUNE")}
            row.update(seed=seed,prediction_directory=str(folder),
                tune_PD=float(p.panel.pearson_delta(pred["tune"]["gene_delta"],truth["tune"])),
                fit_PD=float(p.panel.pearson_delta(pred["fit"]["gene_delta"],truth["fit"])),
                coefficient_row_correlation={s:float(p.panel.pearson_rows(pred[s]["coefficients"],data["targets"][s].cpu().numpy()).mean()) for s in ("fit","tune")},
                restored_population_coefficient_row_correlation={s:float(p.panel.pearson_rows(pred[s]["coefficients"],arrays[("restored" if name=="CURRENT" else "rebuilt")+"_"+s]).mean()) for s in ("fit","tune")},
                teacher_alignment_fit=float(F.cosine_similarity(torch.tensor(pred["fit"]["student_query"],device="cuda"),data["keys"],dim=1).mean()),
                loss_terms=losses,history=history,collapse=p.frozen.collapse_statistics(model,data),retrieval=diag,
                checkpoint_sha256=p.base.sha(folder/"model.pt"),hold_prediction_sha256=p.base.sha(folder/"hold.npz"),
                source_commit=os.environ["GITHUB_SHA"],github_run_id=os.environ["GITHUB_RUN_ID"],
                parent_run="36291627460",parent_viper=p.panel.read_json(PARENT/"cloud_results.ref.json")["snapshot"],
                frozen_student_source_checkpoint_sha256=p.gap.pinned.PINNED_BASELINES[seed])
            row["input_artifact_hashes"]={**template["input_artifact_hashes"],str(Path(__file__)):p.base.sha(Path(__file__)),str(source/"model.pt"):p.base.sha(source/"model.pt")}
            records.append(row)
            p.write(folder/"tune_result.json",row)
    means={name:float(np.mean([r["tune_PD"] for r in records if r["arm"]==name])) for name in NAMES}
    chosen=max(NAMES,key=lambda n:means[n])
    p.write(out/"tune_freeze.json",{"selected_arm":chosen,"selection_metric":"mean TUNE PearsonDelta over seeds123460/123461/123462",
          "candidate_set_declared_before_additional_seed_HOLD":list(NAMES),"mean_TUNE":means,
          "canonical_selection_source_run":"36291627460","new_seed_HOLD_truth_access":False,
          "hold_prediction_sha256":{f"{r['arm']}/{r['seed']}":r["hold_prediction_sha256"] for r in records}})
    hold=p.readout.load(PARENT/"labels/hold.npz")
    np.testing.assert_array_equal(hold["perts"],current["perts"]["hold"])
    for r in records:
        z=p.readout.load(Path(r["prediction_directory"])/"hold.npz")
        score=float(p.panel.pearson_delta(z["gene_delta"],hold["gene_delta"]))
        r.update(step02_hold_PD=score,step03_hold_PD=score,
                 original_current_truth_hold_PD=float(p.panel.pearson_delta(z["gene_delta"],hold["current_gene_delta"])),
                 query_only_hold_PD=float(p.panel.pearson_delta(z["gene_delta_q_only"],hold["gene_delta"])),
                 selected_by_mean_TUNE=r["arm"]==chosen)
    baselines={r["seed"]:r["step03_hold_PD"] for r in records if r["arm"]=="CURRENT"}
    for r in records:
        r["delta_hold_vs_paired_seed_baseline"]=r["step03_hold_PD"]-baselines[r["seed"]]
        r["delta_hold_vs_adopted_canonical_baseline"]=r["step03_hold_PD"]-p.BASELINE
        r["delta_hold_vs_original_0574751"]=r["original_current_truth_hold_PD"]-p.gap.CURRENT
        print("CONFIRM_HOLD",json.dumps({k:r[k] for k in ("arm","seed","tune_PD","step03_hold_PD","delta_hold_vs_paired_seed_baseline")}),flush=True)
    summary={n:{"mean_TUNE":means[n],"mean_HOLD":float(np.mean([r["step03_hold_PD"] for r in records if r["arm"]==n])),
                "mean_paired_HOLD_gain":float(np.mean([r["delta_hold_vs_paired_seed_baseline"] for r in records if r["arm"]==n]))} for n in NAMES}
    p.write(out/"results.json",records);p.write(out/"summary.json",{"selected_arm":chosen,"arms":summary,"seeds":SEEDS,"training_parity_max_parameter_error":parity})
    text=["| Arm | Seed | TUNE PD | HOLD PD | Paired HOLD gain |","|---|---:|---:|---:|---:|"]
    text += [f"| {r['arm']} | {r['seed']} | {r['tune_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold_vs_paired_seed_baseline']:+.9f} |" for r in records]
    (out/"results.md").write_text("\n".join(text)+"\n")


def verify(out):
    p.readout.guard();current,_,arrays=context();errors={}
    for r in p.panel.read_json(out/"results.json"):
        folder=Path(r["prediction_directory"])
        assert p.base.sha(folder/"model.pt")==r["checkpoint_sha256"]
        assert p.base.sha(folder/"hold.npz")==r["hold_prediction_sha256"]
        data=p.arm_data(current,arrays,r["spec"])
        model=p.gap.pinned.initialize("baseline",r["seed"],data["device"])
        model.load_state_dict(torch.load(folder/"model.pt",map_location="cuda",weights_only=False)["state_dict"])
        model.eval();pred,_=p.predict(model,data)
        for s in p.SPLITS:
            z=p.readout.load(folder/(s+".npz"))
            for k in ("coefficients","coefficients_q_only","student_query","identity_z","gene_delta","gene_delta_q_only"):
                np.testing.assert_array_equal(pred[s][k],z[k])
                errors[f"{r['arm']}/{r['seed']}/{s}/{k}"]=float(abs(pred[s][k]-z[k]).max())
    p.write(out/"runner_verification.json",{"verified":True,"max_absolute_error":max(errors.values()),"errors":errors,
          "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("phase",choices=("run","verify"));a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    if args.phase=="run":run(args.out)
    else:verify(args.out)
