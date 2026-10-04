"""Predeclared readout interactions and cumulative historical endpoint closure."""
import argparse,copy,json,os
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_readout as readout
panel,base=gap.panel,gap.base
SPLITS=readout.SPLITS
RUNS={"frozen":"36266603213","extra":"36270247762","restoration":"36271460658","rng":"36272094326","archived":"36270811154"}
def root(key):return gap.ROOT/(RUNS[key]+"-1")
def row_for(key,arm,epoch=None):
    rows=panel.read_json(root(key)/"results.json")
    return copy.deepcopy(next(r for r in rows if r["arm"]==arm and (r.get("selected") if epoch is None and "epoch" in r else epoch is None or r.get("epoch")==epoch)))
def arrays(folder):
    return {s:dict(np.load(folder/(s+".npz"),allow_pickle=False)) for s in SPLITS}
def run(args):
    data=gap.context(args)
    if not args.verify:gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    ix,gi=readout.old_indices(data)
    with np.load(data["scoring"],allow_pickle=False) as z:truthfit=z["global_delta_fit"].astype(np.float32)
    with np.load(args.stack/"response_target_bundle.npz",allow_pickle=False) as z:
        shiftfit=z["gene_shift_fit"].astype(np.float32)
    with np.load(args.stack/"ctrl19_holdout.npz",allow_pickle=False) as z:
        ctrlfit=z["ctrl19_fit"].astype(np.float32)
        predictedfit=z["cluster_probability_fit"].astype(np.float32)@z["cluster_decoder"].astype(np.float32)
    data["shifts"]["fit"]=panel._ridge_predict(ctrlfit,shiftfit,predictedfit,data["shift_penalty"])
    olddecoder=readout.field("historical_coefficients.npz","W").astype(np.float32)[gi]
    ctrl={s:readout.field("historical_controls.npz","predicted_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
    rot=readout.field("historical_rotation.npz","rotation").astype(np.float32)
    semantic=readout.field("historical_semantic.npz","semantic_default").astype(np.float32)
    projection=np.linalg.lstsq(olddecoder.astype(np.float64),data["decoder"].astype(np.float64),rcond=1e-10)[0].T.astype(np.float32)
    oldtruthfit=readout.field("historical_fit_tune_truth.npz","delta_all_fit").astype(np.float32)[ix["fit"]][:,gi]
    native_shifts={s:np.zeros_like(data["shifts"][s]) for s in SPLITS}
    native_shifts["hold"]=readout.field("historical_shift.npz","shift_gene_hold_proxy").astype(np.float32)[ix["hold"]][:,gi]
    records=[];predictions={};errors={}
    def add(name,upstream,source_arrays,decoder,shifts,fittruth,calibrate,changes,native_route=False,evaluation="current"):
        coeff={s:source_arrays[s]["coefficients"] for s in SPLITS}
        route=readout.routes(coeff if native_route else {s:coeff[s]@projection for s in SPLITS},rot,semantic)
        if calibrate:pred,beta,slope,dim=readout.fit_readout(coeff,decoder,shifts,fittruth,ctrl,route)
        else:
            pred={s:np.asarray(coeff[s]@decoder.T+shifts[s],np.float32) for s in SPLITS}
            beta=slope=None;dim=None
        folder=args.out/"arms"/name
        if args.verify:
            for s in SPLITS:
                with np.load(folder/(s+".npz"),allow_pickle=False) as saved:
                    errors[name+"/"+s]=float(np.max(np.abs(saved["gene_delta"]-pred[s])))
            return
        folder.mkdir(parents=True)
        for s in SPLITS:np.savez_compressed(folder/(s+".npz"),perts=data["perts"][s],gene_delta=pred[s],coefficients=coeff[s])
        if calibrate:np.savez_compressed(folder/"readout.npz",ridge_weights=beta,gene_slopes=slope)
        row=copy.deepcopy(upstream)
        row.update(arm=name,upstream_arm=upstream["arm"],changed_components=changes,retrained=False,
            readout_FIT_fitted=calibrate,feature_dimension=dim,historical_diagnostic=True,
            source_commit=os.environ["GITHUB_SHA"],github_run_id=os.environ["GITHUB_RUN_ID"],
            upstream_source_commit=upstream.get("source_commit"),upstream_run_id=upstream.get("github_run_id"),
            tune_PD=float(panel.pearson_delta(pred["tune"],data["truth_tune"])),
            hold_prediction_sha256=base.sha(folder/"hold.npz"),evaluation_surface=evaluation,
            selected=False,selected_config="Predeclared diagnostic; no HOLD selection",
            query_only_hold_scope="Inherited upstream Step02, current shift, before calibration",
            legality={"FIT_used_for_fitting":calibrate,"TUNE_used_for_selection_only":True,
                "FIT_plus_TUNE_refit":False,"HOLD_response_truth_access_before_freeze":False,
                "upstream_strict_certified":False,"historical_upstream_FIT_plus_TUNE":True})
        row["input_artifact_hashes"]={**data["hashes"],**{str(p):base.sha(p) for p in readout.ROOT.iterdir() if p.is_file()}}
        if not row.get("checkpoint_sha256"):raise RuntimeError("Missing upstream checkpoint")
        records.append(row);predictions[name]=(pred,coeff,decoder,shifts)
    cases=[
        ("I_memory_readout","frozen","memory_whiten_smooth",None,False),
        ("I_descriptor_readout","extra","descriptor_exact",16,False),
        ("I_restoration_readout","restoration","C11_duration",None,True),
        ("I_rng_restoration_readout","rng","C14_numerical_order",None,True),
        ("C14_fixed96_readout","rng","C14_numerical_order",96,True)]
    for name,key,arm,epoch,oldbasis in cases:
        row=row_for(key,arm,epoch)
        folder=Path(row["checkpoint"]).parent if "checkpoint" in row else root(key)/"arms"/arm
        add(name,row,arrays(folder),olddecoder if oldbasis else data["decoder"],data["shifts"],truthfit,True,
            row["changed_components"]+["Step03.historical_method"],oldbasis)
    # Direct state comparison determines how much numerical/training residual remains.
    historical=panel.read_json(root("archived")/"historical_diagnostics.json")
    historical.update(arm="archived_selected_state",epoch=96,selected=False)
    saved=arrays(root("archived"))
    historical_coeff={s:readout.field("historical_step02.npz","coeff_pred_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
    for s in SPLITS:saved[s]["coefficients"]=historical_coeff[s]
    add("C15_archived_selected_state",historical,saved,olddecoder,data["shifts"],truthfit,False,
        ["full_historical_Step02","exact_archived_selected_state_residual"],True)
    add("C16_common_FIT_readout",historical,saved,olddecoder,data["shifts"],truthfit,True,
        ["full_historical_Step02","Step03.historical_method"],True)
    add("C17_native_shift_route",historical,saved,olddecoder,native_shifts,truthfit,True,
        ["full_historical_Step02","Step03.historical_method","control.native_shift_route"],True)
    add("C18_native_FIT_truth",historical,saved,olddecoder,native_shifts,oldtruthfit,True,
        ["full_historical_Step02","Step03.historical_method","control.native_shift_route","readout.historical_FIT_response_target"],True)
    add("C19_historical_evaluation",historical,saved,olddecoder,native_shifts,oldtruthfit,True,
        ["full_historical_Step02","Step03.historical_method","control.native_shift_route","readout.historical_FIT_response_target","evaluation.historical_truth"],True,"historical")
    if args.verify:
        if max(errors.values())>1e-6:raise RuntimeError("Fresh readout replay mismatch")
        base.write_json(args.out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),"errors":errors,
            "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
        return
    comparison={}
    for arm in ("C12_batch_seed","C13_batch_draws","C14_numerical_order"):
        rr=row_for("rng",arm,96);pp=arrays(Path(rr["checkpoint"]).parent)
        comparison[arm]={s:{"query_max_abs":float(np.max(np.abs(pp[s]["student_query"]-saved[s]["student_query"]))),
            "coeff_max_abs":float(np.max(np.abs(pp[s]["coefficients"]-saved[s]["coefficients"])))} for s in SPLITS}
    base.write_json(args.out/"training_numerical_closure.json",comparison)
    base.write_json(args.out/"tune_freeze.json",{"selection":"All predeclared diagnostic interactions and sequential component restoration",
        "hold_prediction_hashes":{r["arm"]:r["hold_prediction_sha256"] for r in records},
        "HOLD_response_truth_access_before_freeze":False})
    with np.load(data["scoring"],allow_pickle=False) as z:truthhold=z["global_delta_hold"].astype(np.float32)
    oldhold=readout.field("historical_hold_truth.npz","delta_all_hold").astype(np.float32)[ix["hold"]][:,gi]
    oldtune=readout.field("historical_fit_tune_truth.npz","delta_all_tune").astype(np.float32)[ix["tune"]][:,gi]
    for row in records:
        pred,coeff,decoder,shifts=predictions[row["arm"]]
        truth=oldhold if row["evaluation_surface"]=="historical" else truthhold
        if row["evaluation_surface"]=="historical":
            row["tune_PD_current_surface"]=row["tune_PD"]
            row["tune_PD"]=float(panel.pearson_delta(pred["tune"],oldtune))
        pd=float(panel.pearson_delta(pred["hold"],truth))
        row.update(step02_hold_PD=float(panel.pearson_delta(coeff["hold"]@decoder.T+shifts["hold"],truth)),
            step03_hold_PD=pd,delta_hold=pd-gap.CURRENT,recovered_fraction=(pd-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT))
        print("GAP_FINAL_READOUT",json.dumps({k:row[k] for k in ("arm","tune_PD","step02_hold_PD","step03_hold_PD")}),flush=True)
    native=predictions["C18_native_FIT_truth"][0]
    errors={s:float(np.max(np.abs(native[s]-readout.field("historical_step03.npz","pred_"+readout.OLD[s]).astype(np.float32)[ix[s]][:,gi]))) for s in SPLITS}
    if max(errors.values())>1e-6:raise RuntimeError("Native archived calibration failed to close")
    base.write_json(args.out/"native_endpoint_parity.json",errors)
    base.write_json(args.out/"results.json",records)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--verify",action="store_true");run(p.parse_args())

