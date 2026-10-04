"""Matched student-learning A/Bs; frozen canonical replay is a mandatory gate."""
from __future__ import annotations
import argparse, copy, json, os, time, shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_frozen as frozen
from rico.experiments.archive import direct_mil_gap_readout as readout
panel,base=gap.panel,gap.base
EPOCHS=(8,16,32,48,64,80,96)
SPLITS=("fit","tune","hold")
SPECS=(
 {"arm":"duration","changed":["training.duration"],"epochs":96},
 {"arm":"train_temperature","changed":["training.temperature"],"temperature":.06},
 {"arm":"train_family_weight","changed":["training.family_weight"],"family_weight":0.},
 {"arm":"train_historical_scorer","changed":["training.scorer"],"temperature":.06,"family_weight":0.},
 {"arm":"loss_identity_MSE","changed":["loss.identity_cosine_to_MSE"],"identity":"mse"},
 {"arm":"loss_correlation_zero","changed":["loss.coefficient_correlation_weight"],"corr_weight":0.},
 {"arm":"descriptor_archived","changed":["student.descriptor"],"descriptor":"full","historical_diagnostic":True},
 {"arm":"family144_student","changed":["student.family_block_64_to_144"],"descriptor":"family","historical_diagnostic":True},
 {"arm":"interaction32_student","changed":["student.interaction_block_112_to_32"],"descriptor":"interaction","historical_diagnostic":True},
 {"arm":"family144_similarity","changed":["similarity.family"],"similarity":"historical","frozen_student":True,"historical_diagnostic":True},
 {"arm":"family144_both","changed":["student.family_block_64_to_144","similarity.family"],"descriptor":"family","similarity":"historical","historical_diagnostic":True},
 {"arm":"initial_archived","changed":["student.initial_state"],"initial":"historical","historical_diagnostic":True},
 {"arm":"train_memory_whiten_smooth","changed":["training.value_memory"],"train_memory":"historical"},
 {"arm":"teacher_archived","changed":["teacher.keys"],"teacher":"historical","historical_diagnostic":True},
 {"arm":"response_basis_archived","changed":["coefficient_targets_and_decoder"],"basis":"historical","historical_diagnostic":True},
)

def data_for(spec,args,current):
    data={**current,"legacy":dict(current["legacy"]),"shifts":dict(current["shifts"])}
    with np.load(args.stack/"response_target_bundle.npz",allow_pickle=False) as z:
        target={s:np.asarray(z["coefficient_targets_"+s],np.float32) for s in ("fit","tune")}
    data["teacher_tune"]=None
    if spec.get("teacher")=="historical" or spec.get("basis")=="historical":
        ix=readout.pert_indices(current)
        gi=readout.old_indices(current)[1] if spec.get("basis")=="historical" else None
        manifest=panel.read_json("configs/direct_mil_gap_historical_inputs.json")
        for row in manifest["files"]:
            if base.sha(readout.ROOT/row["role"])!=row["sha256"]:raise RuntimeError("Archived input hash mismatch")
        data["hashes"]={**data["hashes"],**{str(readout.ROOT/r["role"]):r["sha256"] for r in manifest["files"]}}
        if spec.get("teacher")=="historical":
            data["teacher_raw"]=torch.tensor(readout.field("historical_identity.npz","teacher_z_fit")[ix["fit"]],device="cuda")
            data["keys"]=F.normalize(data["teacher_raw"],dim=1)
            data["teacher_tune"]=torch.tensor(readout.field("historical_identity.npz","teacher_z_tune")[ix["tune"]],device="cuda")
        if spec.get("basis")=="historical":
            target={s:readout.field("historical_coefficients.npz","C_"+s).astype(np.float32)[ix[s]] for s in ("fit","tune")}
            data["memory"]=torch.tensor(target["fit"],device="cuda")
            data["decoder"]=readout.field("historical_coefficients.npz","W").astype(np.float32)[gi]
    if spec.get("descriptor") or spec.get("similarity"):
        path=readout.ROOT/"historical_student.npz"
        if base.sha(path)!="1240821cbc704a898127c7fc305719c68a898cadf7bc006fd50a9cafb32793e5":
            raise RuntimeError("Exact historical descriptor hash mismatch")
        ix=readout.pert_indices(current)
        for s in SPLITS:np.testing.assert_array_equal(readout.field("historical_student.npz","perts_"+s).astype(str)[ix[s]],current["perts"][s])
        old={s:readout.field("historical_student.npz","student_feature_"+s).astype(np.float32)[ix[s]] for s in SPLITS}
        # The archived builder and training loader both use FIT standardization.
        if not spec.get("descriptor_exact"):
            old={s:panel.domain_module.fit_standardize(old["fit"],v) for s,v in old.items()}
        if spec.get("family_FIT_only"):
            fp=readout.ROOT/"historical_family_FIT_only.npz"
            if base.sha(fp)!="8bb624d16fb7727f3997e241ce47868c20251844a54bc86504e64be0fbc39e7a":raise RuntimeError("FIT family hash mismatch")
            fam={s:readout.field(fp.name,"family_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
            fam={s:panel.domain_module.fit_standardize(fam["fit"],v) for s,v in fam.items()}
            old={s:np.concatenate([fam[s],old[s][:,144:]],1) for s in SPLITS}
            data["hashes"]={**data["hashes"],str(fp):base.sha(fp)}
        old={s:torch.tensor(v,device="cuda") for s,v in old.items()}
        d=spec.get("descriptor")
        if d=="full":data["student_features"]=old
        if d=="family":data["student_features"]={s:torch.cat([old[s][:,:144],current["legacy"][s][:,64:]],1) for s in SPLITS}
        if d=="interaction":data["student_features"]={s:torch.cat([current["legacy"][s][:,:64],old[s][:,144:]],1) for s in SPLITS}
        if spec.get("similarity"):data["similarity"]={s:old[s][:,:144] for s in SPLITS}
        if spec.get("similarity")=="historical_exact":
            family={s:readout.field("historical_family.npz","family64_"+readout.OLD[s]).astype(np.float32)[ix[s]] for s in SPLITS}
            data["similarity"]={s:torch.tensor(panel.domain_module.fit_standardize(family["fit"],v),device="cuda") for s,v in family.items()}
        data["hashes"]={**data["hashes"],str(path):base.sha(path)}
    raw_memory=data["memory"]
    def transform_memory():
        if not spec.get("memory_numerics"):return panel.domain_module.ridge_whiten_teacher_smooth(raw_memory.cpu().numpy(),data["keys"].cpu().numpy())
        # Exact historical exp-before-normalization order and original raw keys.
        import hashlib
        value=frozen.whiten_only(raw_memory.cpu().numpy())
        keys=data.get("teacher_raw",data["keys"]).cpu().numpy().astype(np.float32)
        keys=keys/np.maximum(np.linalg.norm(keys,axis=1,keepdims=True),1e-8)
        if spec.get("memory_numerics")=="historical_twice":keys=keys/np.maximum(np.linalg.norm(keys,axis=1,keepdims=True),1e-8)
        similarity=keys@keys.T;np.fill_diagonal(similarity,-1e9)
        neighbors=np.argsort(-similarity,axis=1)[:,:4]
        weights=np.exp(np.take_along_axis(similarity,neighbors,axis=1)).astype(np.float32)
        weights/=np.maximum(weights.sum(axis=1,keepdims=True),1e-8)
        value=(.7*value+.3*(weights[:,:,None]*value[neighbors]).sum(axis=1)).astype(np.float32)
        h=hashlib.sha256();h.update(str(value.dtype).encode());h.update(json.dumps(list(value.shape),separators=(",",":")).encode());h.update(np.ascontiguousarray(value).view(np.uint8))
        data["hashes"]={**data["hashes"],"array://historical_order_transformed_memory":h.hexdigest()}
        print("MEMORY_NUMERICS_SHA256",h.hexdigest(),flush=True)
        return value
    if spec.get("memory")=="historical":
        memory=transform_memory()
        data["memory"]=torch.tensor(memory,device="cuda")
    if spec.get("train_memory")=="historical":
        value=transform_memory()
        data["train_memory"]=torch.tensor(value,device="cuda")
    elif spec.get("train_memory")=="raw":data["train_memory"]=raw_memory
    if spec.get("requested"):
        path=args.out/"requested_inputs/descriptor.npz"
        receipt=panel.read_json(path.parent/"build.json")
        if base.sha(path)!=receipt["descriptor_sha256"]:raise RuntimeError("Rebuilt descriptor hash mismatch")
        with np.load(path,allow_pickle=False) as z:
            for s in SPLITS:np.testing.assert_array_equal(z["perts_"+s].astype(str),current["perts"][s])
            family={s:torch.tensor(z["family_"+s],device="cuda") for s in SPLITS}
            interaction={s:torch.tensor(z["interaction_"+s],device="cuda") for s in SPLITS}
        mode=spec["requested"]
        if mode in ("full","family","both","interaction"):
            data["student_features"]={s:torch.cat([family[s] if mode in ("full","family","both") else current["legacy"][s][:,:64],
                interaction[s] if mode in ("full","interaction") else current["legacy"][s][:,64:]],1) for s in SPLITS}
        if mode in ("similarity","both"):data["similarity"]=family
        data["hashes"]={**data["hashes"],str(path):base.sha(path)}
    if spec.get("training_targets")=="historical":
        path=readout.ROOT/"historical_training_targets.npz"
        if base.sha(path)!="387b195778ce7c5a5b33024b3a841fdb9a294bc44ff35ab19d32d8b07da1e5fd":raise RuntimeError("Training target hash mismatch")
        ix=readout.pert_indices(current)
        if spec.get("basis")!="historical":raise RuntimeError("Historical targets require historical response coordinates")
        target={s:readout.field(path.name,"C_"+s).astype(np.float32)[ix[s]] for s in ("fit","tune")}
        data["hashes"]={**data["hashes"],str(path):base.sha(path)}
    data["targets"]={s:torch.tensor(v,device="cuda") for s,v in target.items()}
    return data

def terms(model,data,split,spec,idx=None):
    q,z,zfit=frozen.representations(model,data,split,idx)
    response_query=q
    keys=data["keys"]
    if spec.get("historical_numerics"):
        features=data.get("student_features",data["legacy"])[split]
        if idx is not None:features=features[idx]
        h=model.body(features)
        proto=F.normalize(model.proto(h).reshape(len(features),1,128),dim=2)
        pi=torch.softmax(model.weight(h),dim=1)
        q=F.normalize(torch.sum(pi[:,:,None]*proto,dim=1),dim=1)
        response_query=proto[:,0]
        keys=data.get("teacher_raw",keys)
        logits=torch.logsumexp(torch.einsum("bkd,md->bkm",proto,keys)/spec.get("temperature",.2)+torch.log(pi.clamp_min(1e-8))[:,:,None],dim=1)
    else:
        logits=F.normalize(response_query,dim=1)@keys.T/spec.get("temperature",.2)
    logits=logits+spec.get("family_weight",4.)*(F.normalize(z,dim=1)@F.normalize(zfit,dim=1).T)
    if split=="fit":
        ids=torch.arange(len(q),device="cuda") if idx is None else idx
        logits=logits.clone();logits[torch.arange(len(q),device="cuda"),ids]=-torch.inf
    prediction=torch.softmax(logits,1)@data.get("train_memory",data["memory"])
    target=data["targets"][split] if idx is None else data["targets"][split][idx]
    mse=F.mse_loss(prediction,target)
    corr=1-base.rowcorr_t(prediction,target).mean()
    key=(data.get("teacher_raw",data["keys"]) if spec.get("historical_numerics") else data["keys"]) if split=="fit" else data["teacher_tune"]
    if key is not None:
        teacher=key if idx is None else key[idx]
        identity=F.mse_loss(q,teacher) if spec.get("identity")=="mse" else 1-F.cosine_similarity(q,teacher,dim=1).mean()
    else: identity=torch.full((),float("nan"),device="cuda")
    loss=mse+spec.get("corr_weight",.2)*corr+identity
    return loss,mse,corr,identity

@torch.no_grad()
def checkpoint(model,data,spec,epoch,history,folder):
    folder.mkdir(parents=True)
    torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"epoch":epoch,"spec":spec},folder/"model.pt")
    pred,diag=frozen.predict(model,data,spec.get("inference_temperature",.2),spec.get("inference_family_weight",4.),data["memory"])
    for s in SPLITS:np.savez_compressed(folder/(s+".npz"),**pred[s])
    align=float(F.cosine_similarity(torch.tensor(pred["fit"]["student_query"],device="cuda"),data["keys"],dim=1).mean())
    row={"arm":spec["arm"],"seed":spec.get("seed",123460),"changed_components":spec["changed"],"epoch":epoch,"retrained":not spec.get("frozen_student",False),
         "checkpoint":str(folder/"model.pt"),"checkpoint_sha256":base.sha(folder/"model.pt"),
         "hold_prediction_sha256":base.sha(folder/"hold.npz"),
         "tune_PD":float(panel.pearson_delta(pred["tune"]["gene_delta"],data["truth_tune"])),
         "coefficient_row_correlation":{s:float(panel.pearson_rows(pred[s]["coefficients"],data["targets"][s].cpu().numpy()).mean()) for s in ("fit","tune")},
         "teacher_alignment_fit":align,
         "teacher_alignment_tune":None if data["teacher_tune"] is None else float(F.cosine_similarity(torch.tensor(pred["tune"]["student_query"],device="cuda"),data["teacher_tune"],dim=1).mean()),
         "collapse":frozen.collapse_statistics(model,data),"retrieval":diag,"history":history.copy(),
         "input_artifact_hashes":data["hashes"],"source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"],
         "historical_diagnostic":spec.get("historical_diagnostic",False),
         "legality":{"FIT_used_for_fitting":True,"TUNE_used_for_selection_only":True,"FIT_plus_TUNE_refit":False,
                    "HOLD_response_truth_access_before_freeze":False,"upstream_strict_certified":not spec.get("historical_diagnostic",False)}}
    base.write_json(folder/"tune_result.json",row)
    print("GAP_LEARNING_TUNE",json.dumps({k:row[k] for k in ("arm","epoch","tune_PD","coefficient_row_correlation")}),flush=True)
    return row

def initialize(spec,data):
    model=gap.pinned.initialize("baseline",spec.get("seed",123460),data["device"])
    dim=data.get("student_features",data["legacy"])["fit"].shape[1]
    if dim!=176:
        layer=model.body[0]
        with torch.random.fork_rng(devices=[]):
            replacement=torch.nn.Linear(dim,256).to(data["device"])
        with torch.no_grad():
            replacement.weight.zero_();replacement.bias.copy_(layer.bias)
            replacement.weight[:,:64].copy_(layer.weight[:,:64])
            if spec.get("descriptor")=="family":replacement.weight[:,144:].copy_(layer.weight[:,64:])
            elif spec.get("descriptor")=="interaction":replacement.weight[:,64:].copy_(layer.weight[:,64:96])
            else:raise RuntimeError("Unspecified input-width initialization")
        model.body[0]=replacement
    if spec.get("initial")=="historical":
        path=readout.ROOT/"historical_initial.pt"
        if base.sha(path)!="18e400e4f3d826608632daca9f0331ca9d07337c9a0dd06e1f38f04e63ab658e":raise RuntimeError("Initial checkpoint hash mismatch")
        state=torch.load(path,map_location="cuda",weights_only=False)["model_state_dict"]
        print("ARCHIVED_INITIAL_KEYS",[(k,list(v.shape)) for k,v in state.items()],flush=True)
        model.load_state_dict(state,strict=True)
        data["hashes"]={**data["hashes"],str(path):base.sha(path)}
    return model

def train(spec,args,data):
    if args.resume is not None:
        expected=EPOCHS if spec.get("curve",spec["arm"]=="duration") else (16,)
        source=args.resume/"arms"/spec["arm"]
        if all((source/str(e)/"tune_result.json").exists() for e in expected):
            rows=[]
            for e in expected:
                row=panel.read_json(source/str(e)/"tune_result.json")
                if base.sha(source/str(e)/"model.pt")!=row["checkpoint_sha256"]:raise RuntimeError("Resume checkpoint mismatch")
                destination=args.out/"arms"/spec["arm"]/str(e)
                shutil.copytree(source/str(e),destination)
                row["original_checkpoint"]=row["checkpoint"]
                row["checkpoint"]=str(destination/"model.pt")
                row["reused_after_failure"]=True
                rows.append(row)
            print("REUSED_COMPLETE_FIT",spec["arm"],flush=True)
            return rows
    model=initialize(spec,data)
    if spec.get("reuse_checkpoint"):
        source=Path(spec["reuse_checkpoint"])
        if not source.is_absolute():source=args.out/source
        model.load_state_dict(torch.load(source,map_location="cuda",weights_only=False)["state_dict"]);model.eval()
        row=checkpoint(model,data,spec,16,[],args.out/"arms"/spec["arm"]/"16")
        row.update(retrained=False,reused_student_checkpoint=str(source),reused_student_sha256=base.sha(source))
        return [row]
    if spec.get("frozen_student"):
        model,_=gap.load_model(123460,data)
        return [checkpoint(model,data,spec,16,[],args.out/"arms"/spec["arm"]/"16")]
    optimizer=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(spec.get("seed",123460)+spec.get("batch_seed_offset",29))
    history=[];rows=[]
    for epoch in range(1,spec.get("epochs",16)+1):
        model.train()
        order=torch.randperm(len(data["memory"]),generator=gen,device="cuda")
        if spec.get("historical_batch_order"):
            mapping=torch.tensor(np.argsort(readout.pert_indices(data)["fit"]),device="cuda")
            order=mapping[order]
        logged=[]
        for start in range(0,len(order),base.BATCH):
            values=terms(model,data,"fit",spec,order[start:start+base.BATCH])
            if spec.get("unused_negative_draws",0):
                # Historical zero-weight ranking loss still advanced the batch RNG.
                torch.randint(0,len(order),(len(order[start:start+base.BATCH]),spec["unused_negative_draws"]),generator=gen,device="cuda")
            optimizer.zero_grad(set_to_none=True);values[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP,error_if_nonfinite=True);optimizer.step()
            logged.append([float(v.detach()) for v in values])
        model.eval()
        with torch.no_grad():
            fit=terms(model,data,"fit",spec);tune=terms(model,data,"tune",spec)
        entry={"epoch":epoch,"minibatch_mean":dict(zip(("total","coefficient_MSE","coefficient_corr_loss","identity_loss"),np.mean(logged,0).tolist())),
               "fit":dict(zip(("total","coefficient_MSE","coefficient_corr_loss","identity_loss"),[float(x) for x in fit])),
               "tune":dict(zip(("total","coefficient_MSE","coefficient_corr_loss","identity_loss"),[None if not torch.isfinite(x) else float(x) for x in tune]))}
        history.append(entry)
        print("GAP_LEARNING_EPOCH",json.dumps({"arm":spec["arm"],**entry}),flush=True)
        if spec["arm"]=="duration" and epoch==16:
            original=torch.load(gap.pinned.ORIGINAL/"runs/aligned_legacy/123460/16/model.pt",map_location="cuda",weights_only=False)["state_dict"]
            errors={k:float((v-original[k]).abs().max()) for k,v in model.state_dict().items()}
            base.write_json(args.out/"training_parity.json",{"max_parameter_error":max(errors.values()),"by_parameter":errors})
            if max(errors.values())>1e-7:raise RuntimeError("Reimplemented training differs from frozen epoch16; stop")
        if epoch==16 or (spec.get("curve",spec["arm"]=="duration") and epoch in EPOCHS):
            rows.append(checkpoint(model,data,spec,epoch,history,args.out/"arms"/spec["arm"]/str(epoch)))
    return rows

def verify(args,current):
    rows=panel.read_json(args.out/"results.json");errors={}
    for row in rows:
        spec=torch.load(row["checkpoint"],map_location="cpu",weights_only=False)["spec"];data=data_for(spec,args,current)
        model=initialize(spec,data)
        path=Path(row["checkpoint"])
        if base.sha(path)!=row["checkpoint_sha256"]:raise RuntimeError("Checkpoint hash changed")
        model.load_state_dict(torch.load(path,map_location="cuda",weights_only=False)["state_dict"])
        pred,_=frozen.predict(model,data,spec.get("inference_temperature",.2),spec.get("inference_family_weight",4.),data["memory"])
        for s in SPLITS:
            with np.load(path.parent/(s+".npz"),allow_pickle=False) as saved:
                for field in tuple(k for k in ("coefficients","student_query","gene_delta","gene_delta_q_only") if k in pred[s]):
                    e=float(np.max(np.abs(pred[s][field]-saved[field])));errors[f"{row['arm']}/{row['epoch']}/{s}/{field}"]=e
                    if e>1e-6:raise RuntimeError("Fresh replay failed")
    base.write_json(args.out/"runner_verification.json",{"verified":True,"max_error":max(errors.values()),"errors":errors,
        "github_run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"]})

def main():
    global SPECS
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--verify",action="store_true");p.add_argument("--resume",type=Path);p.add_argument("--specs",type=Path)
    args=p.parse_args()
    if args.specs:SPECS=tuple(panel.read_json(args.specs))
    current=gap.context(args)
    if args.verify:verify(args,current);return
    gap.replay(argparse.Namespace(out=args.out/"baseline"),current)
    base.write_json(args.out/"protocol.json",{"specs":SPECS,"fixed_epoch":16,"duration_checkpoints":EPOCHS,"duration_selection":"greatest TUNE PD, earliest tie",
        "inference":{"temperature":.2,"family_weight":4.,"all_fit_donors":True},"seed":123460,"baseline":panel.read_json(gap.FREEZE),
        "HOLD_response_truth_access_before_freeze":False,"all_fitting":"FIT only; archived upstreams explicitly diagnostic"})
    rows=[];blocked=[]
    for spec in SPECS:
        try:data=data_for(spec,args,current)
        except RuntimeError as error:
            if spec.get("basis")!="historical":raise
            blocked.append({"arm":spec["arm"],"reason":str(error),"HOLD_evaluated":False})
            continue
        rows.extend(train(spec,args,data))
    base.write_json(args.out/"blocked_arms.json",blocked)
    selected={name:max((r for r in rows if r["arm"]==name),key=lambda r:r["tune_PD"])["epoch"] for name in {r["arm"] for r in rows}}
    base.write_json(args.out/"tune_freeze.json",{"selected_epochs":selected,
        "selected_by_TUNE_only":True,"hold_prediction_hashes":{f"{r['arm']}@{r['epoch']}":r["hold_prediction_sha256"] for r in rows}})
    with np.load(current["scoring"],allow_pickle=False) as z:truth=np.asarray(z["global_delta_hold"],np.float32)
    for r in rows:
        with np.load(Path(r["checkpoint"]).parent/"hold.npz",allow_pickle=False) as pred:
            pd=float(panel.pearson_delta(pred["gene_delta"],truth));q=float(panel.pearson_delta(pred["gene_delta_q_only"],truth))
        r.update(step02_hold_PD=pd,step03_hold_PD=pd,query_only_hold_PD=q,delta_hold=pd-gap.CURRENT,
            recovered_fraction=(pd-gap.CURRENT)/(gap.HISTORICAL-gap.CURRENT),selected=r["epoch"]==selected[r["arm"]])
        print("GAP_LEARNING_HOLD",json.dumps({k:r[k] for k in ("arm","epoch","tune_PD","step02_hold_PD","delta_hold","recovered_fraction","selected")}),flush=True)
    base.write_json(args.out/"results.json",rows)

if __name__=="__main__":main()
