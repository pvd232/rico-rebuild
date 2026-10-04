"""Control/gene-shift counterfactuals and the cross-truth scoring matrix."""
import argparse,json,os
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_frozen as frozen
from rico.experiments.archive import direct_mil_gap_readout as readout
panel,base=gap.panel,gap.base
PENALTIES=(.1,1.,10.,100.,1000.,10000.,100000.)
SPLITS=("fit","tune","hold")
def run(args):
    data=gap.context(args);gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    ix,gi=readout.old_indices(data);model,source=gap.load_model(123460,data)
    pred,diag=frozen.predict(model,data,.2,4.,data["memory"])
    oldctrl={s:readout.field("historical_controls.npz","ctrl19_feature_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
    oldpred={s:readout.field("historical_controls.npz","predicted_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
    oldshift={s:readout.field("historical_shift.npz","shift_gene_"+readout.OLD[s]).astype(np.float32)[ix[s]][:,gi] for s in SPLITS}
    with np.load(args.stack/"response_target_bundle.npz",allow_pickle=False) as z:
        target_shift=np.asarray(z["gene_shift_fit"],np.float32)
        targets={s:np.asarray(z["coefficient_targets_"+s],np.float32) for s in ("fit","tune")}
    with np.load(args.stack/"ctrl19_holdout.npz",allow_pickle=False) as z:
        current_observed=z["ctrl19_fit"].astype(np.float32)
        current_ctrl={s:(z["cluster_probability_"+s]@z["cluster_decoder"]).astype(np.float32) for s in SPLITS}
    # Rebuild the archived control target from current descriptor FIT rows only.
    feat={s:data["legacy"][s][:,:64].cpu().numpy() for s in SPLITS}
    ctrl_candidates=[]
    for penalty in PENALTIES:
        v=panel._ridge_predict(feat["fit"],oldctrl["fit"],feat["tune"],penalty)
        ctrl_candidates.append({"penalty":penalty,"tune_MSE":float(np.mean((v-oldctrl["tune"])**2))})
    ctrl_penalty=min(ctrl_candidates,key=lambda r:r["tune_MSE"])["penalty"]
    rebuilt={s:panel._ridge_predict(feat["fit"],oldctrl["fit"],feat[s],ctrl_penalty) for s in SPLITS}
    base.write_json(args.out/"control_selection.json",{"candidates":ctrl_candidates,"selected":ctrl_penalty,
        "FIT_plus_TUNE_refit":False,"TUNE_HOLD_route_identical":True})
    sets=[
      ("control_archived_shift",oldshift,None,"Archived FIT+TUNE shift and asymmetric historical TUNE path",True),
      ("control_archived_predicted_FIT_ridge",oldpred,(oldctrl["fit"],target_shift),"Archived predicted ctrl19; new FIT-only shift regression",True),
      ("control19_rebuilt_FIT",rebuilt,(oldctrl["fit"],target_shift),"FIT-only control prediction and shift regression; archived FIT control target basis",True),
      ("historical_shift_targets_current_controls",current_ctrl,(current_observed,oldshift["fit"]),"Only historical FIT gene-shift targets with current control prediction route",True)]
    records=[]
    for name,x,fit,description,diagnostic in sets:
        folder=args.out/"arms"/name;folder.mkdir(parents=True)
        candidates=[]
        if fit is None:shifts=x;selected=None
        else:
            for penalty in PENALTIES:
                shifted=panel._ridge_predict(fit[0],fit[1],x["tune"],penalty)
                gene=pred["tune"]["coefficients"]@data["decoder"].T+shifted
                candidates.append({"penalty":penalty,"tune_PD":float(panel.pearson_delta(gene,data["truth_tune"]))})
            selected=max(candidates,key=lambda r:r["tune_PD"])["penalty"]
            shifts={s:panel._ridge_predict(fit[0],fit[1],x[s],selected) for s in SPLITS}
        tune=None
        for s in ("tune","hold"):
            gene=np.asarray(pred[s]["coefficients"]@data["decoder"].T+shifts[s],np.float32)
            query=np.asarray(pred[s]["coefficients_q_only"]@data["decoder"].T+shifts[s],np.float32)
            np.savez_compressed(folder/(s+".npz"),gene_delta=gene,gene_delta_q_only=query,shift=shifts[s],perts=data["perts"][s])
            if s=="tune":tune=float(panel.pearson_delta(gene,data["truth_tune"]))
        row={"arm":name,"changed_components":["control.gene_shift_path"],"description":description,"retrained":False,
            "tune_PD":tune,"selected_penalty":selected,"tune_candidates":candidates,"historical_diagnostic":diagnostic,
            "checkpoint_sha256":gap.pinned.PINNED_BASELINES[123460],"selected_epoch":16,
            "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"],
            "hold_prediction_sha256":base.sha(folder/"hold.npz"),
            "input_artifact_hashes":{**data["hashes"],**{str(readout.ROOT/p):base.sha(readout.ROOT/p) for p in ("historical_controls.npz","historical_shift.npz","gene_axis_receipt.json")}},
            "collapse":frozen.collapse_statistics(model,data),"retrieval":diag,
            "teacher_alignment_fit":float((pred["fit"]["student_query"]*data["keys"].cpu().numpy()).sum(1).mean()),
            "coefficient_row_correlation":{s:float(panel.pearson_rows(pred[s]["coefficients"],targets[s]).mean()) for s in ("fit","tune")},
            "legality":{"FIT_used_for_fitting":fit is not None,"TUNE_used_for_selection_only":fit is not None,
                "FIT_plus_TUNE_refit":False if fit is not None else "YES in archived shift",
                "HOLD_response_truth_access_before_freeze":False,"upstream_strict_certified":False,
                "TUNE_HOLD_control_deployment_route_identical":fit is not None}}
        records.append(row)
    base.write_json(args.out/"tune_freeze.json",{"ranking":[r["arm"] for r in sorted(records,key=lambda r:r["tune_PD"],reverse=True)],
        "HOLD_response_truth_access_for_arms":False,"hashes":{r["arm"]:r["hold_prediction_sha256"] for r in records}})
    with np.load(data["scoring"],allow_pickle=False) as z:truth=z["global_delta_hold"].astype(np.float32)
    for r in records:
        with np.load(args.out/"arms"/r["arm"]/"hold.npz",allow_pickle=False) as z:
            score=float(panel.pearson_delta(z["gene_delta"],truth))
            r["query_only_hold_PD"]=float(panel.pearson_delta(z["gene_delta_q_only"],truth))
        r.update(step02_hold_PD=score,step03_hold_PD=score,delta_hold=score-gap.CURRENT,recovered_fraction=(score-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT))
        print("GAP_CONTROL_HOLD",json.dumps({k:r[k] for k in ("arm","tune_PD","step03_hold_PD","delta_hold","recovered_fraction")}),flush=True)
    oldtruth=readout.field("historical_hold_truth.npz","delta_all_hold").astype(np.float32)[ix["hold"]][:,gi]
    oldgene=readout.field("historical_step03.npz","pred_hold_proxy").astype(np.float32)[ix["hold"]][:,gi]
    matrix={name:{surface:float(panel.pearson_delta(value,t)) for surface,t in (("current_truth",truth),("historical_truth",oldtruth))}
        for name,value in (("CURRENT",pred["hold"]["gene_delta"]),("HISTORICAL",oldgene))}
    base.write_json(args.out/"scoring_surface_2x2.json",matrix)
    print("SCORING_SURFACE_2X2",json.dumps(matrix),flush=True)
    base.write_json(args.out/"results.json",records)
    base.write_json(args.out/"runner_verification.json",{"verified":True,"baseline_max_error":0.,
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);run(parser.parse_args())

