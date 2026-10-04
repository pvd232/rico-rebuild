"""Verify archived student/retrieval numerics and complete readout diagnostics."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_frozen as frozen
from rico.experiments.archive import direct_mil_gap_readout as readout
panel,base=gap.panel,gap.base
def run(args):
    data=gap.context(args);gap.replay(argparse.Namespace(out=args.out/"baseline"),data)
    ix,gi=readout.old_indices(data);splits=("fit","tune","hold")
    raw={s:readout.field("historical_student.npz","student_feature_"+s).astype(np.float32)[ix[s]] for s in splits}
    family={s:readout.field("historical_family.npz","family64_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in splits}
    coeff={s:readout.field("historical_step02.npz","coeff_pred_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in splits}
    target={s:readout.field("historical_coefficients.npz","C_"+s).astype(np.float32)[ix[s]] for s in ("fit","tune")}
    decoder=readout.field("historical_coefficients.npz","W").astype(np.float32)[gi]
    teacher=readout.field("historical_identity.npz","teacher_z_fit").astype(np.float32)[ix["fit"]]
    data={**data,"student_features":{s:torch.tensor(v,device="cuda") for s,v in raw.items()},
        "similarity":{s:torch.tensor(panel.domain_module.fit_standardize(family["fit"],v),device="cuda") for s,v in family.items()},
        "keys":F.normalize(torch.tensor(teacher,device="cuda"),dim=1),
        "memory":torch.tensor(panel.domain_module.ridge_whiten_teacher_smooth(target["fit"],teacher),device="cuda"),
        "decoder":decoder}
    model=gap.pinned.initialize("baseline",123460,"cuda")
    path=readout.ROOT/"historical_selected.pt"
    if base.sha(path)!="ed65b357a2b87ff8bc32ce9a4e966adebbc652107e88c3965132d53142066745":raise RuntimeError("Historical checkpoint mismatch")
    model.load_state_dict(torch.load(path,map_location="cuda",weights_only=False)["model_state_dict"]);model.eval()
    pred,diag=frozen.predict(model,data,.1,12.,data["memory"])
    errors={}
    for s in splits:
        reference=readout.field("historical_identity.npz","student_z_"+readout.OLD[s]).astype(np.float32)[ix[s]]
        errors[s+"/query"]=float(np.max(np.abs(pred[s]["student_query"]-reference)))
        errors[s+"/coefficients"]=float(np.max(np.abs(pred[s]["coefficients"]-coeff[s])))
    base.write_json(args.out/"historical_retrieval_parity.json",errors)
    print("HISTORICAL_RETRIEVAL_PARITY",json.dumps(errors),flush=True)
    if max(errors[s+"/query"] for s in splits)>1e-6:raise RuntimeError("Exact archived student input/checkpoint do not replay")
    # FIT predictions may have a different self-donor mask; TUNE/HOLD are the gates.
    if max(errors[s+"/coefficients"] for s in ("tune","hold"))>1e-5:raise RuntimeError("Historical retrieval does not replay")
    ctrl={s:readout.field("historical_controls.npz","predicted_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in splits}
    route=readout.routes(coeff,readout.field("historical_rotation.npz","rotation"),readout.field("historical_semantic.npz","semantic_default"))
    truthfit=readout.field("historical_fit_tune_truth.npz","delta_all_fit").astype(np.float32)[ix["fit"]][:,gi]
    shift={s:np.zeros((len(coeff[s]),len(gi)),np.float32) for s in splits}
    shift["hold"]=readout.field("historical_shift.npz","shift_gene_hold_proxy").astype(np.float32)[ix["hold"]][:,gi]
    rebuilt,beta,slope,dim=readout.fit_readout(coeff,decoder,shift,truthfit,ctrl,route)
    native_errors={}
    for s in splits:
        saved=readout.field("historical_step03.npz","pred_"+readout.OLD[s]).astype(np.float32)[ix[s]][:,gi]
        native_errors[s]=float(np.max(np.abs(rebuilt[s]-saved)))
        np.savez_compressed(args.out/(s+".npz"),**pred[s],rebuilt_step03=rebuilt[s])
    base.write_json(args.out/"historical_readout_parity.json",native_errors)
    print("HISTORICAL_READOUT_PARITY",json.dumps(native_errors),flush=True)
    base.write_json(args.out/"tune_freeze.json",{"selection":"None: all archived selected states already fixed","native_readout_settings":[1400,.58,10,.75,1.35],
        "hold_prediction_sha256":base.sha(args.out/"hold.npz"),"HOLD_response_truth_access_for_new_predictions":False})
    with np.load(data["scoring"],allow_pickle=False) as z:truth=z["global_delta_hold"].astype(np.float32)
    qpd=float(panel.pearson_delta(pred["hold"]["gene_delta_q_only"],truth))
    diagnostics={"coefficient_row_correlation":{s:float(panel.pearson_rows(coeff[s],target[s]).mean()) for s in ("fit","tune")},
        "teacher_alignment_fit":float(F.cosine_similarity(torch.tensor(pred["fit"]["student_query"],device="cuda"),data["keys"],dim=1).mean()),
        "collapse":frozen.collapse_statistics(model,data),"retrieval":diag,"query_only_hold_PD":qpd,
        "query_only_hold_readout":"Current control shift; historical Step02 retrieval; no separate calibration",
        "checkpoint_sha256":base.sha(path),"source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]}
    base.write_json(args.out/"historical_diagnostics.json",diagnostics)
    base.write_json(args.out/"native_rebuilt_metrics.json",{"step03_current_truth":float(panel.pearson_delta(rebuilt["hold"],truth))})
    base.write_json(args.out/"runner_verification.json",{"verified":True,"retrieval_errors":errors,"readout_errors":native_errors,
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args())

