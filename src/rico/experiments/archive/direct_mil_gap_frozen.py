"""Frozen scorer and donor-memory substitutions; no student retraining."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_gap as gap
panel, base, pinned = gap.panel, gap.base, gap.pinned
SPLITS = ("fit", "tune", "hold")

def whiten_only(coeff):
    value = np.asarray(coeff, np.float64)
    mean = value.mean(0, keepdims=True)
    std = np.maximum(value.std(0, keepdims=True), 1e-6)
    z = (value - mean) / std
    eig, vec = np.linalg.eigh(z.T @ z / max(len(z)-1, 1))
    order = np.argsort(eig)[::-1]
    eig, vec = np.maximum(eig[order], 0), vec[:, order]
    return (((z @ vec * np.sqrt(eig / (eig + 1.))) @ vec.T) * std + mean).astype(np.float32)

def predefined_arms(data):
    raw = data["memory"].cpu().numpy()
    keys = data["keys"].cpu().numpy()
    return [
        ("CURRENT", .2, 4., raw, []),
        ("scorer_temperature", .1, 4., raw, ["inference.temperature"]),
        ("scorer_family_weight", .2, 12., raw, ["inference.family_weight"]),
        ("scorer_all_donors", .2, 4., raw, ["inference.support (no-op: both use all 1427 FIT donors)"]),
        ("scorer_historical", .1, 12., raw, ["inference.scorer"]),
        ("memory_whiten", .2, 4., whiten_only(raw), ["memory.ridge_whiten"]),
        ("memory_whiten_smooth", .2, 4., panel.domain_module.ridge_whiten_teacher_smooth(raw, keys), ["memory.ridge_whiten_teacher_smooth"]),
    ]

def retrieval_stats(weight, family_logits, response_logits, split):
    finite = ~torch.eye(len(weight), device=weight.device, dtype=torch.bool) if split == "fit" else torch.ones_like(weight, dtype=torch.bool)
    entropy = -(weight * weight.clamp_min(1e-30).log()).sum(1)
    return {"mean_entropy": float(entropy.mean()), "mean_effective_donors_entropy": float(entropy.exp().mean()),
            "mean_effective_donors_simpson": float((1 / weight.square().sum(1)).mean()),
            "mean_top1_mass": float(weight.max(1).values.mean()), "mean_top10_mass": float(weight.topk(10, dim=1).values.sum(1).mean()),
            "family_logit_mean": float(family_logits[finite].mean()), "family_logit_std": float(family_logits[finite].std()),
            "response_logit_mean": float(response_logits[finite].mean()), "response_logit_std": float(response_logits[finite].std())}

def representations(model,data,split,idx=None):
    if "student_features" not in data and "similarity" not in data:
        return panel.representations(model,"aligned_legacy",data,split,idx)
    features=data.get("student_features",data["legacy"])[split]
    if idx is not None:features=features[idx]
    query=model(features)
    similarity=data.get("similarity",{k:v[:,:64] for k,v in data["legacy"].items()})
    identity=similarity[split] if idx is None else similarity[split][idx]
    return query,identity,similarity["fit"]

@torch.no_grad()
def collapse_statistics(model,data):
    query,z,_=representations(model,data,"fit")
    result={}
    for name,value in (("identity_z",z),("student_query",query)):
        unit=F.normalize(value,dim=1);n=len(unit)
        energy=torch.linalg.svdvals(value-value.mean(0)).square()
        result[name]={"dimension":value.shape[1],"norm_mean":float(value.norm(dim=1).mean()),
            "mean_coordinate_std":float(value.std(0,unbiased=False).mean()),
            "pairwise_cosine_mean":float((unit.sum(0).square().sum()-n)/(n*(n-1))),
            "centered_stable_rank":float(energy.sum()/energy.max().clamp_min(1e-12))}
    return result

@torch.no_grad()
def predict(model, data, temperature, family_weight, memory):
    results, diagnostics = {}, {}
    for s in SPLITS:
        query, identity, identity_fit = representations(model, data, s)
        response = F.normalize(query, dim=1) @ data["keys"].T / temperature
        family = family_weight * (F.normalize(identity, dim=1) @ F.normalize(identity_fit, dim=1).T)
        logits = response + family
        qlogits = response.clone()
        if s == "fit":
            logits.fill_diagonal_(-torch.inf)
            qlogits.fill_diagonal_(-torch.inf)
        weights = torch.softmax(logits, 1)
        coeff = (weights @ memory).cpu().numpy().astype(np.float32)
        qcoeff = (torch.softmax(qlogits, 1) @ memory).cpu().numpy().astype(np.float32)
        results[s] = {"perts": data["perts"][s], "coefficients": coeff, "coefficients_q_only": qcoeff,
                      "student_query": query.cpu().numpy(), "identity_z": identity.cpu().numpy()}
        if s != "fit":
            results[s].update(gene_delta=np.asarray(coeff @ data["decoder"].T + data["shifts"][s], np.float32),
                              gene_delta_q_only=np.asarray(qcoeff @ data["decoder"].T + data["shifts"][s], np.float32))
        diagnostics[s] = retrieval_stats(weights, family, response, s)
    return results, diagnostics

def run(args):
    data = gap.context(args)
    gap.replay(argparse.Namespace(out=args.out / "baseline"), data)
    model, source = gap.load_model(123460, data)
    with np.load(args.stack / "response_target_bundle.npz", allow_pickle=False) as bundle:
        targets = {s: np.asarray(bundle["coefficient_targets_" + s], np.float32) for s in ("fit", "tune")}
    arms = predefined_arms(data)
    policy = {"phase": "single_factor_frozen", "arms": [{"arm": a,"temperature": t,"family_weight": f,"changed_components": c} for a,t,f,_,c in arms],
              "baseline_replay_run_id": "36266353390", "canonical_seed":123460, "student_epoch":16,
              "selection": "Predeclared historical values; rank on TUNE only after all arms. No HOLD-based selection.",
              "FIT_used_for_fitting": True, "TUNE_used_for_selection_only": True, "FIT_plus_TUNE_refit": False,
              "HOLD_response_truth_access_before_freeze": False,
              "baseline_gate_reads_only_already_frozen_baseline_HOLD": True,
              "source_commit": os.environ["GITHUB_SHA"], "github_run_id": os.environ["GITHUB_RUN_ID"],
              "input_artifact_hashes": data["hashes"], "checkpoint_sha256": pinned.PINNED_BASELINES[123460],
              "viper_root": panel.read_json(gap.FREEZE)["checkpoint"]}
    base.write_json(args.out / "protocol.json", policy)
    collapse = panel.collapse_statistics(model, "aligned_legacy", data)
    records = []
    for name, temp, fw, memory_np, changes in arms:
        memory = torch.as_tensor(memory_np, device=data["device"])
        predictions, diagnostics = predict(model, data, temp, fw, memory)
        folder = args.out / "arms" / name
        folder.mkdir(parents=True)
        np.save(folder / "memory.npy", memory_np, allow_pickle=False)
        for split, pred in predictions.items():
            np.savez_compressed(folder / (split + ".npz"), **pred)
        fitq = predictions["fit"]["student_query"]
        alignment = float(F.cosine_similarity(torch.as_tensor(fitq, device=data["device"]), data["keys"], dim=1).mean())
        row = {"arm": name, "changed_components": changes, "retrained": False, "seed": 123460, "selected_epoch":16,
               "tune_PD": float(panel.pearson_delta(predictions["tune"]["gene_delta"], data["truth_tune"])),
               "coefficient_row_correlation": {s: float(panel.pearson_rows(predictions[s]["coefficients"], targets[s]).mean()) for s in ("fit","tune")},
               "loss_terms": {s: {"coefficient_MSE": float(np.mean((predictions[s]["coefficients"]-targets[s])**2)),
                                   "coefficient_corr_loss": 1-float(panel.pearson_rows(predictions[s]["coefficients"], targets[s]).mean()),
                                   "identity_cosine_loss": 1-alignment if s=="fit" else None} for s in ("fit","tune")},
               "fit_coefficient_diagnostic": "leave-one-donor-out; supervised FIT identities are not out-of-fold",
               "teacher_alignment_fit":alignment,"teacher_alignment_tune":None,
               "unavailable_diagnostics":{"teacher_alignment_tune":"Frozen current archive contains only FIT teacher keys"},
               "collapse":collapse,"retrieval":diagnostics,"checkpoint_sha256":pinned.PINNED_BASELINES[123460],
               "memory_sha256":base.sha(folder/"memory.npy"),
               "hold_prediction_sha256":base.sha(folder/"hold.npz"),
               "input_artifact_hashes":data["hashes"],"source_commit":os.environ["GITHUB_SHA"],
               "github_run_id":os.environ["GITHUB_RUN_ID"],"viper_root":policy["viper_root"],
               "legality":{k:policy[k] for k in ("FIT_used_for_fitting","TUNE_used_for_selection_only","FIT_plus_TUNE_refit","HOLD_response_truth_access_before_freeze")}}
        if name=="CURRENT":
            for s in ("tune","hold"):
                with np.load(source / (s+".npz"),allow_pickle=False) as saved:
                    for k in ("coefficients","gene_delta","coefficients_q_only","gene_delta_q_only"):
                        np.testing.assert_array_equal(saved[k],predictions[s][k])
        records.append(row)
        base.write_json(folder/"tune_result.json",row)
        print("GAP_ARM_TUNE",json.dumps({k:row[k] for k in ("arm","tune_PD","coefficient_row_correlation")}),flush=True)
    ranking = sorted(records,key=lambda r:r["tune_PD"],reverse=True)
    base.write_json(args.out/"tune_freeze.json",{"ranking":[r["arm"] for r in ranking],"selection_metric":"TUNE_PD",
                    "all_predictions_frozen":True,"HOLD_response_truth_access_for_arms":False,
                    "prediction_hashes":{r["arm"]:r["hold_prediction_sha256"] for r in records}})
    with np.load(data["scoring"],allow_pickle=False) as archive:
        truth = np.asarray(archive["global_delta_hold"],np.float32)
        np.testing.assert_array_equal(archive["perts_hold"].astype(str),data["perts"]["hold"])
    for r in records:
        with np.load(args.out/"arms"/r["arm"]/"hold.npz",allow_pickle=False) as pred:
            pd = float(panel.pearson_delta(pred["gene_delta"],truth))
            r["query_only_hold_PD"] = float(panel.pearson_delta(pred["gene_delta_q_only"],truth))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,delta_hold=pd-gap.CURRENT,
                 recovered_fraction=(pd-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT),
                 step03_mode="current_identity_readout")
        print("GAP_ARM_HOLD",json.dumps({k:r[k] for k in ("arm","tune_PD","step02_hold_PD","step03_hold_PD","delta_hold","recovered_fraction")}),flush=True)
    base.write_json(args.out/"results.json",records)
    base.write_json(args.out/"runner_verification.json",{"verified":True,"baseline_max_absolute_error":0.,
                    "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"]})
    header="| Arm | Changed from current | Retrained? | TUNE PD | Step02 HOLD PD | Step03 HOLD PD | Delta HOLD | Recovered gap |\n|---|---|---|---:|---:|---:|---:|---:|\n"
    lines=[f"| {r['arm']} | {', '.join(r['changed_components']) or 'none'} | No | {r['tune_PD']:.9f} | {r['step02_hold_PD']:.9f} | {r['step03_hold_PD']:.9f} | {r['delta_hold']:+.9f} | {100*r['recovered_fraction']:.2f}% |" for r in records]
    (args.out/"results.md").write_text(header+"\n".join(lines)+"\n")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args)

if __name__=="__main__":
    main()
