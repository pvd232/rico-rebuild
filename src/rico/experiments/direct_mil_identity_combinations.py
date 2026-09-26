"""Complete the 15 nonempty subsets of the four frozen teacher identity blocks."""
from __future__ import annotations
import argparse, itertools, platform, shutil
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from rico.experiments import direct_mil_head_identity_ablation as heads
prior,base,panel=heads.prior,heads.base,heads.panel
PREVIOUS=base.EXP/"head_identity_ablation/20260926-r1"
CONCAT=base.EXP/"concat_identity_ablation/36279657630-1"
BLOCKS=(("F","family64",64),("C","control64",64),("P","ppi112",112),("G","graph_genept64",64))
ALL_SUBSETS=tuple(combo for count in range(1,5) for combo in itertools.combinations(range(4),count))
REUSED={(0,):(PREVIOUS,"heads4_family64"),(1,):(PREVIOUS,"heads4_control64"),
    (2,):(PREVIOUS,"heads4_ppi112"),(3,):(PREVIOUS,"heads4_graph_genept64"),
    (1,2,3):(CONCAT,"heads4_concat240")}
NEW_SUBSETS=tuple(combo for combo in ALL_SUBSETS if combo not in REUSED)

def label(combo):return "+".join(BLOCKS[i][0] for i in combo)
def arm_name(combo):return "heads4_combo_"+"".join(BLOCKS[i][0].lower() for i in combo)
def descriptor_for(values,combo):
    return {split:np.concatenate([values[BLOCKS[i][1]][split] for i in combo],axis=1)
        for split in panel.SPLITS}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    if platform.node()!="mantra-rico-l4" or not torch.cuda.is_available():raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1);out=args.out;out.mkdir(parents=True,exist_ok=False)
    base.write_json(out/"protocol.json",{"seed":prior.SEED,"blocks":BLOCKS,"heads":4,
        "all_combinations":[label(c) for c in ALL_SUBSETS],"new_combinations":[label(c) for c in NEW_SUBSETS],
        "teacher_epochs":40,"student_epochs":16,"teacher_selection":"Original FIT LOO rule",
        "selection":"Rank all15 on TUNE before opening HOLD truth in this run; prior HOLD already seen",
        "identity_encoder":"sum(block widths)->256->128; direct ordered concatenation, no extra normalization",
        "unchanged":"Response64/selected cells,student176,objectives,batches,memory,decoder,control shift,scorer",
        "scope":"Teacher conditioning only; reuse5 completed arms and train10 new arms plus baseline student parity"})
    source,data=prior.prepare(out)
    frozen=panel.read_json(Path("reports/concat_identity_ablation_20260926/descriptor_manifest.json"))
    descriptor_path=PREVIOUS/"identity_descriptors.npz"
    if base.sha(descriptor_path)!=frozen["source_sha256"]:raise RuntimeError("Frozen descriptor hash drift")
    upstream=panel.read_json(PREVIOUS/"descriptor_manifest.json")
    for path,digest in upstream["files_sha256"].items():
        if base.sha(Path(path))!=digest:raise RuntimeError("Upstream dependency drift: "+path)
    with np.load(descriptor_path,allow_pickle=False) as z:
        values={name:{s:np.array(z[name+"_"+s],np.float32) for s in panel.SPLITS} for _,name,_ in BLOCKS}
        for s in panel.SPLITS:
            np.testing.assert_array_equal(z["perts_"+s].astype(str),source.perts[s])
            np.testing.assert_array_equal(values["family64"][s],source.identity[s])
            np.testing.assert_array_equal(values["ppi112"][s],data["legacy"][s][:,64:].cpu().numpy())
            for _,name,width in BLOCKS:
                assert values[name][s].shape==(len(source.perts[s]),width)
                assert np.isfinite(values[name][s]).all()
    shutil.copyfile(descriptor_path,out/"identity_descriptors.npz")
    shutil.copyfile(PREVIOUS/"descriptor_manifest.json",out/"upstream_descriptor_manifest.json")
    shutil.copyfile(PREVIOUS/"cloud_results.ref.json",out/"head_panel_cloud.ref.json")
    shutil.copyfile(CONCAT/"cloud_results.ref.json",out/"concat_panel_cloud.ref.json")
    (out/"graph_assets").mkdir()
    layouts={}
    for combo in ALL_SUBSETS:
        offset=0;layout=[]
        for i in combo:
            _,name,width=BLOCKS[i]
            layout.append({"name":name,"start":offset,"stop":offset+width});offset+=width
        layouts[label(combo)]={"input_dim":offset,"blocks":layout}
    base.write_json(out/"descriptor_manifest.json",{"source_sha256":base.sha(descriptor_path),
        "layouts":layouts,"normalization":upstream["normalization"],"limitation":upstream["limitation"]})
    rows={};errors={};reuse_receipts={}
    tune_fields=("tune_PD","student_epoch","student_sha256","teacher_keys_sha256",
        "teacher_selected_epoch","teacher_fit_LOO_coeff_corr","teacher_parameters")
    for combo,(root,old_arm) in REUSED.items():
        arm=arm_name(combo);folder=out/arm
        shutil.copytree(root/old_arm,folder)
        old=panel.read_json(folder/"result.json")
        for name,key in (("student.pt","student_sha256"),("teacher_keys.npy","teacher_keys_sha256")):
            if base.sha(folder/name)!=old[key]:raise RuntimeError("Reused checkpoint drift")
        rows[combo]={k:old[k] for k in tune_fields}
        rows[combo].update(arm=arm,combination=label(combo),input_dim=layouts[label(combo)]["input_dim"],heads=4,reused=True)
        reuse_receipts[arm]={"directory":str(root/old_arm),"original_arm":old_arm,
            "student_sha256":old["student_sha256"],"teacher_keys_sha256":old["teacher_keys_sha256"]}
        meta=panel.read_json(folder/"teacher.json")
        errors[arm+"/teacher_prior_replay"]=meta["saved_teacher_replay_max_error"]
        for k,value in panel.read_json(folder/"student_verification.json").items():errors[arm+"/"+k+"/prior_replay"]=value
    # Fresh baseline student plus teacher replay checks the current numerical execution.
    combo=(0,);arm=arm_name(combo);folder=out/arm;keys=np.load(folder/"teacher_keys.npy")
    np.testing.assert_array_equal(keys,np.load(prior.CACHE/"teacher_keys.npy"))
    teacher=heads.ConditionedTeacher(64,4).to(data["device"])
    teacher.load_state_dict(torch.load(folder/"teacher.pt",map_location=data["device"],weights_only=True)["state_dict"])
    teacher.eval()
    with torch.no_grad():
        replay=heads.keys_for(teacher,torch.tensor(source.identity["fit"],device=data["device"]),
            torch.tensor(source.bags_fit,device=data["device"]),torch.tensor(source.masks_fit,device=data["device"]))
    errors["baseline_teacher_current_replay"]=float(np.max(np.abs(replay.cpu().numpy()-keys)))
    if errors["baseline_teacher_current_replay"]>1e-6:raise RuntimeError("Baseline teacher drift")
    del teacher,replay
    baseline=prior.student(arm,keys,data,out)
    if abs(baseline["tune_PD"]-.34798872555138527)>2e-6:raise RuntimeError("Baseline TUNE drift")
    rows[combo].update(baseline)
    for k,value in panel.read_json(folder/"student_verification.json").items():errors[arm+"/"+k+"/current_replay"]=value
    for combo in NEW_SUBSETS:
        arm=arm_name(combo);identity=descriptor_for(values,combo);dim=layouts[label(combo)]["input_dim"]
        assert identity["fit"].shape==(len(source.perts["fit"]),dim)
        teacher_source=replace(source,identity=identity)
        torch.cuda.reset_peak_memory_stats()
        keys,meta=heads.train_teacher(arm,source.bags_fit,teacher_source,out,data["device"],
            lambda unused,dim=dim:heads.ConditionedTeacher(dim,4))
        row=prior.student(arm,keys,data,out)
        row.update(combination=label(combo),input_dim=dim,heads=4,reused=False,
            teacher_selected_epoch=meta["selected_epoch"],teacher_fit_LOO_coeff_corr=meta["fit_loo_coeff_rowcorr"],
            teacher_parameters=meta["parameter_count"])
        rows[combo]=row
        errors[arm+"/teacher_current_replay"]=meta["saved_teacher_replay_max_error"]
        for k,value in panel.read_json(out/arm/"student_verification.json").items():
            errors[arm+"/"+k+"/current_replay"]=value
        base.write_json(out/"progress.json",list(rows.values()))
        prior.emit("ARM_DONE",{"combination":label(combo),"tune_PD":row["tune_PD"],
            "new_arms_completed":sum(not r["reused"] for r in rows.values()),"new_arms_total":len(NEW_SUBSETS)})
    assert len(rows)==15 and len(NEW_SUBSETS)==10
    ordered=[rows[c] for c in ALL_SUBSETS]
    selected=max(ordered,key=lambda r:r["tune_PD"])["combination"]
    freeze={"selected_combination":selected,"rows":ordered,"HOLD_truth_opened_in_this_run":False,"prior_HOLD_seen":True}
    base.write_json(out/"tune_freeze.json",freeze)
    base.write_json(out/"reuse_receipts.json",reuse_receipts)
    with np.load(source.scoring_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str),source.perts["hold"])
        truth=np.asarray(z["global_delta_hold"],np.float32)
    reference=None;scores_by_combo={}
    for row in ordered:
        with np.load(out/row["arm"]/"hold.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["perts"].astype(str),source.perts["hold"])
            scores=panel.pearson_rows(z["gene_delta"],truth)
            row["hold_PD"]=float(panel.pearson_delta(z["gene_delta"],truth))
        if reference is None:reference=scores
        scores_by_combo[row["combination"]]=scores
        diff=scores-reference;rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        row["hold_delta_vs_baseline"]=float(diff.mean())
        row["tune_delta_vs_baseline"]=row["tune_PD"]-baseline["tune_PD"]
        row["paired_perturbation_bootstrap_ci95"]=np.quantile(means,[.025,.975]).tolist()
        base.write_json(out/row["arm"]/"result.json",row)
        prior.emit("FINAL_ARM",{k:v for k,v in row.items() if k!="student_history"})
    # Matched marginal differences with all other descriptor blocks fixed.
    marginals=[]
    by_label={r["combination"]:r for r in ordered}
    for combo in ALL_SUBSETS:
        for i in range(4):
            if i in combo:continue
            augmented=tuple(sorted((*combo,i)));a,b=label(combo),label(augmented)
            diff=scores_by_combo[b]-scores_by_combo[a]
            rng=np.random.default_rng(98721)
            means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
            marginals.append({"added":BLOCKS[i][0],"from":a,"to":b,
                "tune_delta":by_label[b]["tune_PD"]-by_label[a]["tune_PD"],
                "hold_delta":float(diff.mean()),"paired_bootstrap_ci95":np.quantile(means,[.025,.975]).tolist()})
    base.write_json(out/"marginal_differences.json",marginals)
    canonical_error=abs(ordered[0]["hold_PD"]-.574751385138619)
    if canonical_error>2e-6 or max(errors.values())>1e-6:raise RuntimeError("Verification failed")
    # Check reused HOLD scores still match the prior published records.
    for combo,(root,old_arm) in REUSED.items():
        original=panel.read_json(root/old_arm/"result.json")
        if abs(rows[combo]["hold_PD"]-original["hold_PD"])>2e-6:raise RuntimeError("Reused score drift")
    base.write_json(out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),
        "errors":errors,"canonical_hold_error":canonical_error,"reused_HOLD_scores_match":True,
        "new_arms":10,"total_combinations":15})
    base.write_json(out/"results.json",{"selected_on_TUNE":selected,"rows":ordered,
        "scope":"One matched seed;5 reused and10 new arms; prior HOLD already seen; intervals cover perturbations only"})
    prior.emit("COMPLETE",{"out":str(out),"selected_on_TUNE":selected})

if __name__=="__main__":main()
