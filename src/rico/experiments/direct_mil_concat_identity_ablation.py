"""Concatenate the three previously screened teacher identity descriptors."""
from __future__ import annotations
import argparse, platform, shutil
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from rico.experiments import direct_mil_head_identity_ablation as heads
prior,base,panel=heads.prior,heads.base,heads.panel
PREVIOUS=base.EXP/"head_identity_ablation/20260926-r1"
ARM="heads4_concat240"
BLOCKS=(("control64",64),("ppi112",112),("graph_genept64",64))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if platform.node()!="mantra-rico-l4" or not torch.cuda.is_available():
        raise RuntimeError("Authorized L4 required")
    torch.set_num_threads(1)
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    base.write_json(out/"protocol.json",{
        "seed":prior.SEED,"blocks":BLOCKS,"identity_encoder":[240,256,128],
        "response_encoder":[64,256,128],"heads":4,"teacher_epochs":40,"student_epochs":16,
        "teacher_selection":"Original FIT LOO correlation checkpoint rule",
        "comparison":"One new concat arm plus canonical baseline replay; fixed budgets",
        "selection":"Record TUNE ranking before this run opens HOLD truth",
        "prior_HOLD_seen":True,"HOLD_labels_used_for_training":False,
        "unchanged":"Original selected cells, student176, objectives, batches, decoder, control shift and scorer",
        "upstream":"Reuse exact prior frozen descriptors and their per-block scaling; no additional normalization",
        "scope":"Teacher identity conditioning only; no Family64 block in concat, but student/scorer retain Family64"})
    source,data=prior.prepare(out)
    with np.load(PREVIOUS/"identity_descriptors.npz",allow_pickle=False) as z:
        descriptor={}
        for split in panel.SPLITS:
            np.testing.assert_array_equal(z["perts_"+split].astype(str),source.perts[split])
            np.testing.assert_array_equal(z["family64_"+split],source.identity[split])
            np.testing.assert_array_equal(z["ppi112_"+split],data["legacy"][split][:,64:].cpu().numpy())
            blocks=[np.asarray(z[name+"_"+split],np.float32) for name,_ in BLOCKS]
            for value,(_,width) in zip(blocks,BLOCKS,strict=True):
                assert value.shape==(len(source.perts[split]),width)
                assert np.isfinite(value).all()
            descriptor[split]=np.concatenate(blocks,axis=1)
            assert descriptor[split].shape[1]==240
        np.savez_compressed(out/"identity_concat240.npz",
            **{split:values for split,values in descriptor.items()},
            **{"perts_"+split:source.perts[split] for split in panel.SPLITS})
    upstream=panel.read_json(PREVIOUS/"descriptor_manifest.json")
    for path,digest in upstream["files_sha256"].items():
        if base.sha(Path(path))!=digest:raise RuntimeError("Upstream descriptor dependency drift: "+path)
    shutil.copyfile(PREVIOUS/"descriptor_manifest.json",out/"upstream_descriptor_manifest.json")
    shutil.copyfile(PREVIOUS/"cloud_results.ref.json",out/"upstream_cloud.ref.json")
    shutil.copyfile(PREVIOUS/"identity_descriptors.npz",out/"upstream_identity_descriptors.npz")
    base.write_json(out/"descriptor_manifest.json",{
        "blocks":[{"name":name,"width":width} for name,width in BLOCKS],
        "input_dimension":240,"source":str(PREVIOUS/"identity_descriptors.npz"),
        "source_sha256":base.sha(PREVIOUS/"identity_descriptors.npz"),
        "output_sha256":base.sha(out/"identity_concat240.npz"),
        "source_axes_and_baseline_features_exactly_equal":True,
        "normalization":upstream["normalization"],"limitation":upstream["limitation"]})
    (out/"graph_assets").mkdir()
    # Reuse the already reproduced teacher; retrain the baseline student as a parity gate.
    arm="heads4_family64";folder=out/arm;folder.mkdir()
    for name in ("teacher.pt","teacher_keys.npy","teacher.json"):
        shutil.copyfile(PREVIOUS/arm/name,folder/name)
    keys=np.load(folder/"teacher_keys.npy")
    np.testing.assert_array_equal(keys,np.load(prior.CACHE/"teacher_keys.npy"))
    baseline_teacher=heads.ConditionedTeacher(64,4).to(data["device"])
    baseline_teacher.load_state_dict(torch.load(folder/"teacher.pt",map_location=data["device"],weights_only=True)["state_dict"])
    baseline_teacher.eval()
    with torch.no_grad():
        replay=heads.keys_for(baseline_teacher,torch.tensor(source.identity["fit"],device=data["device"]),
            torch.tensor(source.bags_fit,device=data["device"]),torch.tensor(source.masks_fit,device=data["device"]))
    teacher_error=float(np.max(np.abs(replay.cpu().numpy()-keys)))
    if teacher_error>1e-6:raise RuntimeError("Baseline teacher parity failed")
    del replay,baseline_teacher
    baseline=prior.student(arm,keys,data,out)
    if abs(baseline["tune_PD"]-.34798872555138527)>2e-6:raise RuntimeError("Baseline TUNE drift")
    meta=panel.read_json(folder/"teacher.json")
    baseline.update(heads=4,descriptor="family64",teacher_selected_epoch=meta["selected_epoch"],
        teacher_fit_LOO_coeff_corr=meta["fit_loo_coeff_rowcorr"],teacher_parameters=meta["parameter_count"])
    torch.cuda.reset_peak_memory_stats()
    teacher_source=replace(source,identity=descriptor)
    keys,meta=heads.train_teacher(ARM,source.bags_fit,teacher_source,out,data["device"],
        lambda unused:heads.ConditionedTeacher(240,4))
    row=prior.student(ARM,keys,data,out)
    row.update(heads=4,descriptor="control64+ppi112+graph_genept64",
        teacher_selected_epoch=meta["selected_epoch"],
        teacher_fit_LOO_coeff_corr=meta["fit_loo_coeff_rowcorr"],teacher_parameters=meta["parameter_count"])
    rows=[baseline,row];selected=max(rows,key=lambda item:item["tune_PD"])["arm"]
    base.write_json(out/"tune_freeze.json",{"selected":selected,"rows":rows,
        "HOLD_truth_opened_in_this_run":False,"prior_panel_HOLD_seen":True})
    with np.load(source.scoring_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str),source.perts["hold"])
        truth=np.asarray(z["global_delta_hold"],np.float32)
    reference=None
    for item in rows:
        with np.load(out/item["arm"]/"hold.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["perts"].astype(str),source.perts["hold"])
            scores=panel.pearson_rows(z["gene_delta"],truth)
            item["hold_PD"]=float(panel.pearson_delta(z["gene_delta"],truth))
        if reference is None:reference=scores
        diff=scores-reference
        rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        item["hold_delta_vs_baseline"]=float(diff.mean())
        item["tune_delta_vs_baseline"]=item["tune_PD"]-baseline["tune_PD"]
        item["paired_perturbation_bootstrap_ci95"]=np.quantile(means,[.025,.975]).tolist()
        base.write_json(out/item["arm"]/"result.json",item)
        prior.emit("FINAL_ARM",{k:v for k,v in item.items() if k!="student_history"})
    canonical_error=abs(baseline["hold_PD"]-.574751385138619)
    if canonical_error>2e-6:raise RuntimeError("Canonical HOLD drift")
    errors={"baseline_teacher":teacher_error,"concat_teacher":meta["saved_teacher_replay_max_error"]}
    for item in rows:
        for k,value in panel.read_json(out/item["arm"]/"student_verification.json").items():
            errors[item["arm"]+"/"+k]=value
    base.write_json(out/"runner_verification.json",{"verified":max(errors.values())<=1e-6,
        "max_error":max(errors.values()),"errors":errors,"canonical_hold_error":canonical_error})
    base.write_json(out/"results.json",{"selected_on_TUNE":selected,"rows":rows,
        "scope":"One follow-up seed; original HOLD already seen; bootstrap covers perturbations only"})
    prior.emit("COMPLETE",{"out":str(out),"selected_on_TUNE":selected})

if __name__=="__main__":main()
