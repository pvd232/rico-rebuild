"""Readout-only 2x2, exact archived endpoint checks, and FIT-only readout counterpart."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_frozen as frozen
panel, base = gap.panel, gap.base
ROOT=gap.ROOT/"historical_inputs"
SPLITS=("fit","tune","hold")
OLD={"fit":"fit","tune":"tune","hold":"hold_proxy"}

def field(name,key):
    with np.load(ROOT/name,allow_pickle=True) as z: return np.asarray(z[key])

def pert_indices(data):
    indices={}
    for s in SPLITS:
        names=field("historical_coefficients.npz","perts_"+s).astype(str)
        lookup={p:i for i,p in enumerate(names)}
        if len(lookup)!=len(names) or set(names)!=set(data["perts"][s]): raise RuntimeError("Historical perturbation membership differs")
        indices[s]=np.array([lookup[p] for p in data["perts"][s]])
    return indices

def old_indices(data):
    indices=pert_indices(data)
    with np.load(panel.SOURCE/"stack/response_target_bundle.npz",allow_pickle=False) as z: genes=z["response_gene_ids"].astype(str)
    oldgenes=field("historical_fit_tune_truth.npz","genes_hvg").astype(str)
    if len(set(oldgenes))!=len(oldgenes): raise RuntimeError("Historical gene names are not unique")
    receipt_path=ROOT/"gene_axis_receipt.json"
    if receipt_path.exists():
        import hashlib
        receipt=json.loads(receipt_path.read_text())
        assert receipt["matches"],"Empty identifier receipt"
        assert hashlib.sha256("\n".join(genes).encode()).hexdigest()==receipt["current_gene_ids_sha256"]
        assert hashlib.sha256("\n".join(oldgenes).encode()).hexdigest()==receipt["historical_gene_symbols_sha256"]
        data["gene_axis_alignment"]=receipt
        return indices,np.arange(len(genes))
    if set(oldgenes)==set(genes):
        lookup={p:i for i,p in enumerate(oldgenes)}
        gi=np.array([lookup[p] for p in genes])
    else:
        # Historical symbols and current Ensembl identifiers use different naming
        # systems. Establish positional equivalence using every FIT response,
        # without opening HOLD. Do not infer equivalence from equal dimensions.
        old_global=(field("historical_fit_tune_truth.npz","delta_all_fit")+
                    field("historical_fit_tune_truth.npz","matched_ctrl_mean_fit")-
                    field("historical_fit_tune_truth.npz","global_ctrl_mean"))[indices["fit"]]
        with np.load(data["scoring"],allow_pickle=False) as z:
            current_global=np.asarray(z["global_delta_fit"],np.float32)
        error=float(np.max(np.abs(old_global-current_global)))
        if error>1e-5:raise RuntimeError(f"FIT response fingerprint does not establish gene-axis equivalence: {error}")
        if len(np.unique(np.round(old_global.T,5),axis=0))!=len(genes):
            raise RuntimeError("Ambiguous FIT gene-response fingerprints")
        gi=np.arange(len(genes))
        print("GENE_AXIS_FIT_FINGERPRINT_VERIFIED",error,flush=True)
        data["gene_axis_alignment"]={"method":"All 1427 FIT global-response rows establish positional equivalence",
            "max_absolute_error":error,"historical_names":"gene symbols","current_names":"Ensembl identifiers","HOLD_used":False}
    return indices,gi

def standardized(values):
    return {s: panel.domain_module.fit_standardize(values["fit"],values[s]) for s in SPLITS}

def design(coeff, ctrl, route):
    device=torch.device("cuda")
    ct={s:torch.tensor(coeff[s],device=device) for s in SPLITS}
    mean=ct["fit"].mean(0,keepdim=True)
    std=ct["fit"].std(0,keepdim=True,unbiased=False).clamp_min(1e-6)
    control=standardized(ctrl)
    routez=standardized(route) if route is not None else None
    out={}
    for s in SPLITS:
        parts=[torch.nan_to_num((ct[s]-mean)/std)]
        if routez is not None:parts.append(torch.tensor(routez[s],device=device))
        parts.extend([torch.tensor(control[s],device=device),torch.ones((len(coeff[s]),1),device=device)])
        out[s]=torch.cat(parts,1)
    return out

def routes(coeff, rotation, semantic):
    raw={}
    for s in SPLITS:
        rotated=np.asarray(coeff[s]@rotation,np.float32)
        signed=np.concatenate([np.maximum(rotated,0),np.maximum(-rotated,0)],axis=1).astype(np.float32)
        raw[s]=np.asarray((signed@semantic)/np.maximum(signed.sum(1,keepdims=True),1e-8),np.float32)
    return raw

def fit_readout(coeff,decoder,shifts,truth_fit,ctrl,route):
    x=design(coeff,ctrl,route)
    # Exact historical numerical order: GPU float32 coefficient decode and ridge,
    # then host float32 gene-slope reduction; all fitting rows are FIT.
    decoded={s:torch.tensor(coeff[s],device="cuda")@torch.tensor(decoder.T,device="cuda") for s in SPLITS}
    shift={s:torch.tensor(shifts[s],device="cuda") for s in SPLITS}
    base_pred={s:decoded[s]+shift[s] for s in SPLITS}
    residual=torch.tensor(truth_fit,device="cuda")-base_pred["fit"]
    gram=x["fit"].T@x["fit"]+1400.*torch.eye(x["fit"].shape[1],device="cuda")
    beta=torch.cholesky_solve(x["fit"].T@residual,torch.linalg.cholesky(gram))
    corrected={s:(base_pred[s]+.58*(x[s]@beta)).cpu().numpy().astype(np.float32) for s in SPLITS}
    numerator=np.sum(corrected["fit"]*truth_fit,axis=0)+10.
    denominator=np.sum(corrected["fit"]**2,axis=0)+10.
    slope=np.clip(numerator/np.maximum(denominator,1e-8),.75,1.35).astype(np.float32)
    return {s:corrected[s]*slope[None,:] for s in SPLITS},beta.cpu().numpy(),slope,x["fit"].shape[1]

def run(args):
    data=gap.context(args)
    gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    manifest=panel.read_json("configs/direct_mil_gap_historical_inputs.json")
    for row in manifest["files"]:
        if base.sha(ROOT/row["role"])!=row["sha256"]:raise RuntimeError("Historical byte mismatch")
    ix,gi=old_indices(data)
    old_decoder=field("historical_coefficients.npz","W").astype(np.float32)[gi]
    old_coeff={s:field("historical_step02.npz","coeff_pred_"+OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
    old_ctrl={s:field("historical_controls.npz","predicted_"+OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
    rotation=field("historical_rotation.npz","rotation").astype(np.float32)
    semantic=field("historical_semantic.npz","semantic_default").astype(np.float32)
    with np.load(data["scoring"],allow_pickle=False) as z:
        truth_fit=np.asarray(z["global_delta_fit"],np.float32)
    with np.load(args.stack/"response_target_bundle.npz",allow_pickle=False) as z:
        shift_fit=np.asarray(z["gene_shift_fit"],np.float32)
    with np.load(args.stack/"ctrl19_holdout.npz",allow_pickle=False) as z:
        ctrl_fit=np.asarray(z["ctrl19_fit"],np.float32)
        current_ctrl={s:np.asarray(z["cluster_probability_"+s],np.float32)@np.asarray(z["cluster_decoder"],np.float32) for s in SPLITS}
    data["shifts"]["fit"]=panel._ridge_predict(ctrl_fit,shift_fit,current_ctrl["fit"],data["shift_penalty"])
    model,source=gap.load_model(123460,data)
    current_preds,current_diag=frozen.predict(model,data,.2,4.,data["memory"])
    current_coeff={s:current_preds[s]["coefficients"] for s in SPLITS}
    for s in SPLITS:
        current_preds[s]["gene_delta"]=np.asarray(current_coeff[s]@data["decoder"].T+data["shifts"][s],np.float32)
    # Historical route has its own coordinate basis. Project the fixed current
    # decoder into that basis; never treat equal widths as equivalent geometry.
    projection=np.linalg.lstsq(old_decoder.astype(np.float64),data["decoder"].astype(np.float64),rcond=1e-10)[0].T.astype(np.float32)
    route_current=routes({s:current_coeff[s]@projection for s in SPLITS},rotation,semantic)
    route_old=routes(old_coeff,rotation,semantic)
    policy={"selection":"All settings fixed from historical config; rank only by common global-control TUNE PD",
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"],
        "checkpoint_sha256":gap.pinned.PINNED_BASELINES[123460],"archival_inputs":manifest,
        "input_artifact_hashes":data["hashes"],"FIT_plus_TUNE_refit":False,
        "HOLD_response_truth_access_before_freeze":False,
        "controls_and_shift":"Current frozen shift remains fixed throughout 2x2; historical readout adds its archived ctrl19 features",
        "historical_route_adaptation":"Current coefficients projected through fixed decoders into historical response basis",
        "archival_features_legality":"Historical diagnostic: historical control/response representation provenance not strict-certified",
        "legal_readout":"Coefficient + current predicted control + intercept; FIT-only calibration; no archived route"}
    base.write_json(args.out/"protocol.json",policy)
    records=[]; predictions={}
    def add(name,upstream,readout,pred,coeff,diag,dimension=None,beta=None,slope=None,legal=False):
        folder=args.out/"arms"/name;folder.mkdir(parents=True)
        for s in SPLITS:np.savez_compressed(folder/(s+".npz"),perts=data["perts"][s],gene_delta=pred[s],coefficients=coeff[s])
        if beta is not None:np.savez_compressed(folder/"readout.npz",ridge_weights=beta,gene_slopes=slope)
        row={"arm":name,"changed_components":[upstream,readout],"retrained_student":False,
            "readout_FIT_fitted":readout!="current","tune_PD":float(panel.pearson_delta(pred["tune"],data["truth_tune"])),
            "upstream":upstream,"readout":readout,"feature_dimension":dimension,
            "historical_diagnostic":not legal,"legality":{"FIT_used_for_fitting":readout!="current","TUNE_used_for_selection_only":True,
                "FIT_plus_TUNE_refit":False,"HOLD_response_truth_access_before_freeze":False,
                "upstream_strict_certified":legal},"source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"],
            "checkpoint_sha256":gap.pinned.PINNED_BASELINES[123460] if upstream=="current" else None,
            "hold_prediction_sha256":base.sha(folder/"hold.npz"),"retrieval":diag,
            "selected_epoch":16 if upstream=="current" else 96}
        records.append(row);predictions[name]=pred
    current_base={s:current_preds[s]["gene_delta"] for s in SPLITS}
    old_base={s:np.asarray(old_coeff[s]@old_decoder.T+data["shifts"][s],np.float32) for s in SPLITS}
    add("current_current","current","current",current_base,current_coeff,current_diag,legal=True)
    add("historical_step02_current_readout","historical_step02","current",old_base,old_coeff,None)
    for name,coeff,decoder,route,upstream in (
        ("current_historical_readout",current_coeff,data["decoder"],route_current,"current"),
        ("historical_step02_historical_readout",old_coeff,old_decoder,route_old,"historical_step02")):
        pred,beta,slope,dim=fit_readout(coeff,decoder,data["shifts"],truth_fit,old_ctrl,route)
        add(name,upstream,"historical_246",pred,coeff,current_diag if upstream=="current" else None,dim,beta,slope)
    pred,beta,slope,dim=fit_readout(current_coeff,data["decoder"],data["shifts"],truth_fit,current_ctrl,None)
    add("current_FIT_only_readout","current","legal_coeff_ctrl",pred,current_coeff,current_diag,dim,beta,slope,legal=True)
    base.write_json(args.out/"tune_freeze.json",{"ranking":[r["arm"] for r in sorted(records,key=lambda r:r["tune_PD"],reverse=True)],
        "all_predictions_frozen":True,"HOLD_response_truth_access_for_arms":False,
        "hold_prediction_hashes":{r["arm"]:r["hold_prediction_sha256"] for r in records}})
    with np.load(data["scoring"],allow_pickle=False) as z:truth_hold=np.asarray(z["global_delta_hold"],np.float32)
    old_truth=field("historical_hold_truth.npz","delta_all_hold").astype(np.float32)[ix["hold"]][:,gi]
    old_shift=field("historical_shift.npz","shift_gene_hold_proxy").astype(np.float32)[ix["hold"]][:,gi]
    old_gene=field("historical_step03.npz","pred_hold_proxy").astype(np.float32)[ix["hold"]][:,gi]
    endpoint={"historical_step02_original_truth":float(panel.pearson_delta(old_coeff["hold"]@old_decoder.T+old_shift,old_truth)),
        "historical_step03_original_truth":float(panel.pearson_delta(old_gene,old_truth)),
        "historical_step03_common_truth":float(panel.pearson_delta(old_gene,truth_hold)),
        "historical_step02_common_truth":float(panel.pearson_delta(old_coeff["hold"]@old_decoder.T+old_shift,truth_hold)),
        "truth_max_absolute_difference":float(np.max(np.abs(old_truth-truth_hold)))}
    base.write_json(args.out/"historical_endpoint_parity.json",endpoint)
    print("HISTORICAL_ENDPOINT",json.dumps(endpoint),flush=True)
    if abs(endpoint["historical_step03_original_truth"]-gap.HISTORICAL)>1e-7:
        raise RuntimeError("Historical endpoint mismatch: no historical attribution")
    for r in records:
        pred=predictions[r["arm"]]
        score=float(panel.pearson_delta(pred["hold"],truth_hold))
        step02=float(panel.pearson_delta((current_base if r["upstream"]=="current" else old_base)["hold"],truth_hold))
        r.update(step02_hold_PD=step02,step03_hold_PD=score,delta_hold=score-gap.CURRENT,recovered_fraction=(score-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT))
        print("GAP_READOUT_HOLD",json.dumps({k:r[k] for k in ("arm","tune_PD","step02_hold_PD","step03_hold_PD","delta_hold","recovered_fraction")}),flush=True)
    base.write_json(args.out/"results.json",records)
    base.write_json(args.out/"runner_verification.json",{"verified":True,"baseline_max_error":0.,"historical_endpoint":endpoint,
        "github_run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"]})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
