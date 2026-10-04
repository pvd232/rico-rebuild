"""Final frozen-candidate uncertainty, provenance capsule and closure diagnostics."""
import argparse,copy,hashlib,json,os,platform,shutil
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_readout as ro
from rico.experiments.archive import direct_mil_gap_frozen as frozen
panel,base=gap.panel,gap.base
FINAL_RUN="36272666552"
CLOSURE_RUN="36273471442"
def digest_array(v):
    h=hashlib.sha256();h.update(str(v.dtype).encode());h.update(json.dumps(list(v.shape),separators=(",",":")).encode());h.update(np.ascontiguousarray(v).view(np.uint8));return h.hexdigest()
def run(args):
    data=gap.context(args)
    if not args.verify:gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    ix,gi=ro.old_indices(data)
    decoder=ro.field("historical_coefficients.npz","W").astype(np.float32)[gi]
    ctrl={s:ro.field("historical_controls.npz","predicted_"+ro.OLD[s]).astype(np.float32)[ix[s]] for s in ro.SPLITS}
    truthfit=ro.field("historical_fit_tune_truth.npz","delta_all_fit").astype(np.float32)[ix["fit"]][:,gi]
    rot=ro.field("historical_rotation.npz","rotation").astype(np.float32);sem=ro.field("historical_semantic.npz","semantic_default").astype(np.float32)
    closure=panel.read_json(gap.ROOT/(CLOSURE_RUN+"-1")/"results.json")
    chosen=next(r for r in closure if r["selected"])
    historical_policy=max(closure,key=lambda r:-r["history"][-1]["tune"]["coefficient_corr_loss"])
    cases=[("final_restoration_TUNE_PD_readout",chosen),("final_restoration_fixed96_readout",next(r for r in closure if r["epoch"]==96)),
           ("final_restoration_TUNE_coefficient_policy",historical_policy)]
    records=[];predictions={};errors={}
    for name,source in cases:
        p=Path(source["checkpoint"]).parent
        saved={s:dict(np.load(p/(s+".npz"),allow_pickle=False)) for s in ro.SPLITS}
        coeff={s:saved[s]["coefficients"] for s in ro.SPLITS}
        shifts={s:np.zeros((len(coeff[s]),len(gi)),np.float32) for s in ro.SPLITS}
        shifts["hold"]=ro.field("historical_shift.npz","shift_gene_hold_proxy").astype(np.float32)[ix["hold"]][:,gi]
        pred,beta,slope,dim=ro.fit_readout(coeff,decoder,shifts,truthfit,ctrl,ro.routes(coeff,rot,sem))
        folder=args.out/"arms"/name
        if args.verify:
            for s in ro.SPLITS:
                with np.load(folder/(s+".npz"),allow_pickle=False) as z:errors[name+"/"+s]=float(np.max(np.abs(pred[s]-z["gene_delta"])))
            continue
        folder.mkdir(parents=True)
        for s in ro.SPLITS:np.savez_compressed(folder/(s+".npz"),gene_delta=pred[s],coefficients=coeff[s],perts=data["perts"][s])
        np.savez_compressed(folder/"readout.npz",ridge_weights=beta,gene_slopes=slope)
        row=copy.deepcopy(source)
        row.update(arm=name,retrained=False,readout_FIT_fitted=True,selected=False,upstream_run_id=source["github_run_id"],
            changed_components=source["changed_components"]+["native_control_shift","native_Step03"],
            source_commit=os.environ["GITHUB_SHA"],github_run_id=os.environ["GITHUB_RUN_ID"],
            tune_PD=float(panel.pearson_delta(pred["tune"],data["truth_tune"])),hold_prediction_sha256=base.sha(folder/"hold.npz"),
            selected_config="TUNE coefficient policy" if "coefficient_policy" in name else "TUNE current PD" if "TUNE_PD" in name else "Predeclared epoch96 diagnostic",
            query_only_hold_scope="Upstream Step02 with current control shift; no calibration")
        records.append(row);predictions[name]=(pred,coeff,shifts,saved)
    if args.verify:
        if max(errors.values())>1e-6:raise RuntimeError("Fresh final readout replay failed")
        base.write_json(args.out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),"errors":errors,
            "github_run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"]})
        return
    base.write_json(args.out/"tune_freeze.json",{"hold_prediction_hashes":{r["arm"]:r["hold_prediction_sha256"] for r in records},
        "HOLD_response_truth_access_before_freeze":False,"selection":"Cases declared in source; TUNE-only policy comparison over requested fixed checkpoint curve"})
    with np.load(data["scoring"],allow_pickle=False) as z:truth=z["global_delta_hold"].astype(np.float32)
    oldtruth=ro.field("historical_hold_truth.npz","delta_all_hold").astype(np.float32)[ix["hold"]][:,gi]
    for r in records:
        pred,coeff,shifts,_=predictions[r["arm"]];pd=float(panel.pearson_delta(pred["hold"],truth))
        r.update(step02_hold_PD=float(panel.pearson_delta(coeff["hold"]@decoder.T+shifts["hold"],truth)),step03_hold_PD=pd,
            historical_truth_hold_PD=float(panel.pearson_delta(pred["hold"],oldtruth)),delta_hold=pd-gap.CURRENT,recovered_fraction=(pd-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT))
        print("FINAL_CLOSURE",json.dumps({k:r[k] for k in ("arm","epoch","tune_PD","step02_hold_PD","step03_hold_PD","historical_truth_hold_PD")}),flush=True)
    base.write_json(args.out/"results.json",records)
    target_diffs={}
    for s in ("fit","tune"):
        a=ro.field("historical_training_targets.npz","C_"+s).astype(np.float32)
        b=ro.field("historical_coefficients.npz","C_"+s).astype(np.float32)
        target_diffs[s]=float(np.max(np.abs(a-b)))
    teacher=ro.field("historical_identity.npz","teacher_z_fit").astype(np.float32)
    audit={"historical_training_target_vs_inference_value_maxabs":target_diffs,
        "teacher_array_sha256":digest_array(teacher),"expected_original_teacher_array_sha256":"55c3fb09eb4a84a39222c38c40f1c9628364e4371c24e4fe0f29f7c55689a377",
        "transformed_memory_sha256":closure[0]["input_artifact_hashes"].get("array://historical_order_transformed_memory"),
        "expected_original_transformed_memory_sha256":"520e59fa56b737d36365a161e6308b962e23537c3b6444191cef8a758b6546b6",
        "nonidentity_perturbation_positions":{s:int(np.sum(ix[s]!=np.arange(len(ix[s])))) for s in ro.SPLITS},
        "current_environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0)},
        "historical_environment":{"numpy":"1.26.4","torch":"2.10.0+cu129","cuda":"12.9"},
        "query_and_coefficient_maxabs":{}}
    for name,(_,_,_,saved) in predictions.items():
        audit["query_and_coefficient_maxabs"][name]={s:{
            "query":float(np.max(np.abs(saved[s]["student_query"]-ro.field("historical_identity.npz","student_z_"+ro.OLD[s]).astype(np.float32)[ix[s]]))),
            "coefficients":float(np.max(np.abs(saved[s]["coefficients"]-ro.field("historical_step02.npz","coeff_pred_"+ro.OLD[s]).astype(np.float32)[ix[s]])))} for s in ro.SPLITS}
    base.write_json(args.out/"closure_audit.json",audit)
    candidate_rows=panel.read_json(gap.ROOT/(FINAL_RUN+"-1")/"results.json");deltas=[]
    for r in candidate_rows:
        with np.load(Path(r["checkpoint"]).parent/"hold.npz",allow_pickle=False) as z:new=z["gene_delta"]
        original=gap.pinned.ORIGINAL/"runs/aligned_legacy"/str(r["seed"])/"16/hold.npz"
        with np.load(original,allow_pickle=False) as z:old=z["gene_delta"]
        deltas.append(panel.pearson_rows(new,truth)-panel.pearson_rows(old,truth))
    d=np.asarray(deltas,np.float64);rng=np.random.default_rng(20260926);n=10000
    perturbations=rng.integers(0,d.shape[1],(n,d.shape[1]));seeds=rng.integers(0,3,(n,3))
    crossed=np.array([d[ss][:,pp].mean() for ss,pp in zip(seeds,perturbations)])
    uncertainty={"mean_delta":float(d.mean()),"per_seed":d.mean(1).tolist(),"draws":n,"bootstrap_seed":20260926,
        "ci95_perturbations_given_three_seeds":np.quantile(d.mean(0)[perturbations].mean(1),[.025,.975]).tolist(),
        "ci95_crossed_seed_and_perturbations":np.quantile(crossed,[.025,.975]).tolist(),
        "limitations":"Descriptive only: three seeds, fixed teacher and split; omits selection uncertainty; repeatedly observed HOLD is not a new independent test."}
    base.write_json(args.out/"candidate_uncertainty.json",uncertainty)
    np.savez_compressed(args.out/"candidate_paired_deltas.npz",delta=d,perts=data["perts"]["hold"])
    # Exact archived inputs plus complete checkpoint/prediction provenance are persisted once.
    shutil.copytree(ro.ROOT,args.out/"pinned_historical_inputs")
    receipt=[]
    for p in sorted((args.out/"pinned_historical_inputs").iterdir()):
        if p.is_file():receipt.append({"relative_path":str(p.relative_to(args.out)),"sha256":base.sha(p),"bytes":p.stat().st_size})
    base.write_json(args.out/"historical_inputs_manifest.json",receipt)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--verify",action="store_true");run(p.parse_args())

