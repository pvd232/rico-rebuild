"""Single-seed input ablation for the frozen response-cell MIL teacher.

The only architecture change is the input width of response_encoder[0].
Teacher loss/selection, 192-cell bags, 4-head attention, latent128, student16,
FIT memory, decoder, shift and metric are inherited from source commit 95187fa.
"""
from __future__ import annotations
import argparse, copy, json, os, platform, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rico.experiments import direct_mil_1500_clean_recovery as base
from rico.experiments import direct_mil_unified_encoder_panel as panel
from rico.experiments.clean_mil_frozen_teacher import PrivilegedTeacher
from rico.experiments.clean_mil_ablation import COEFF_ENCODER_RIDGE, _select_even_rows
from rico.domain.direct_mil import DirectMILStudent

SEED = 123460
ROOT = base.EXP / "direct_mil_1500_clean_recovery"
CACHE = base.EXP / "targeted_architecture_audit/36146908076-1"
ARMS = ("svd64", "coeff210", "gene5000")
BASE_COMMIT = "95187fabb09db342ab848f5c9c77c2a9c8eb4f2a"

def emit(tag, value):
    print(tag, json.dumps(value), flush=True)

class InputTeacher(PrivilegedTeacher):
    def __init__(self, input_dim):
        # Construct the original model first. All common parameters and RNG draws
        # are identical to the frozen 64D teacher's initial state.
        super().__init__(64, 128)
        if input_dim != 64:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED + 7001)
                first = nn.Linear(input_dim, 256)
            with torch.no_grad():
                first.bias.copy_(self.response_encoder[0].bias)
            self.response_encoder[0] = first

def prepare(out):
    device = torch.device("cuda")
    base.seed_all(SEED)
    scoring = base.BASE_ROOT / "global_control_scoring_truth.npz"
    source = base._load_data(stack_root=ROOT/"stack", scoring_path=scoring,
        teacher_root=ROOT/"teacher1500", max_cells=192, device=device)
    old = panel.read_json(CACHE/"loader_diagnostics.json")
    for k, v in old["source_sha256"].items():
        if source.diagnostics["source_sha256"][k] != v:
            raise RuntimeError("Frozen source hash drift: "+k)
    receipt = panel.read_json(Path("reports/direct_mil_targeted_inputs.ref.json"))
    checked = {}
    for item in receipt["files"]:
        p = Path("/home/machina") / item["path"]
        if p.name in ("features.npz", "teacher_keys.npy"):
            checked[str(p)] = base.sha(p)
            if checked[str(p)] != item["sha256"]:
                raise RuntimeError("Cached feature/key hash drift")
    with np.load(CACHE/"features.npz", allow_pickle=False) as z:
        legacy = {s:torch.tensor(z["input_"+s],device=device) for s in panel.SPLITS}
        for s in panel.SPLITS:
            np.testing.assert_array_equal(z["perts_"+s].astype(str), source.perts[s])
            np.testing.assert_array_equal(z["input_"+s][:,:64], source.identity[s])
    with np.load(ROOT/"stack/family64.npz", allow_pickle=False) as z:
        hgnc = {s:z["hgnc_ids_"+("hold_proxy" if s=="hold" else s)].astype(str)
                for s in panel.SPLITS}
    data = {"device":device,"legacy":legacy,"perts":source.perts,"hgnc_ids":hgnc,
        "keys":F.normalize(torch.tensor(np.load(CACHE/"teacher_keys.npy"),device=device),dim=1),
        "memory":torch.tensor(source.coeff["fit"],device=device),"decoder":source.decoder,
        "shifts":{"tune":source.shift_tune_pred,"hold":source.shift_hold_pred},
        "truth_tune":source.truth_tune}
    base.write_json(out/"input_manifest.json",{"base_commit":BASE_COMMIT,
        "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "host":platform.node(),"gpu":torch.cuda.get_device_name(),
        "torch":torch.__version__,"numpy":np.__version__,
        "loader":source.diagnostics,"checked_cache":checked,
        "scoring_path":str(scoring),"cuda":torch.version.cuda})
    return source, data

def additional_inputs(source, out, device):
    parent = ROOT/"teacher1500/build_matched_control_residuals"
    summary = parent/"matched_control_residuals/responses/matched_control_residuals.npz"
    residual_path = parent/"matched_control_residual_cells/responses/matched_control_residual_cells.npy"
    with np.load(summary,allow_pickle=False) as z:
        labels=z["residual_cell_perturbation_labels"].astype(str)
        splits=z["residual_cell_split_labels"].astype(str)
        cell_ids=z["residual_cell_ids"].astype(str)
    residual=np.load(residual_path,mmap_mode="r")
    assert residual.shape[1] == 5000
    decoder=source.decoder
    gram=np.asarray(decoder.T@decoder,np.float64)
    encoder=(np.asarray(decoder,np.float64)@np.linalg.inv(
        gram+COEFF_ENCODER_RIDGE*np.eye(gram.shape[0]))).astype(np.float32)
    _,singular,vh=np.linalg.svd(np.asarray(source.coeff["fit"],np.float64),full_matrices=False)
    svd=vh[:64].T.astype(np.float32)
    response=source.coeff["fit"]@svd
    m64=response.mean(0);s64=np.maximum(response.std(0),1e-6)
    m210=source.coeff["fit"].mean(0);s210=np.maximum(source.coeff["fit"].std(0),1e-6)
    m5000=source.matched_fit.mean(0);s5000=np.maximum(source.matched_fit.std(0),1e-6)
    bag210=np.zeros((*source.masks_fit.shape,210),np.float32)
    bag5000=np.zeros((*source.masks_fit.shape,5000),np.float32)
    rows=np.full(source.masks_fit.shape,-1,np.int64)
    index={}
    for i,(split,pert) in enumerate(zip(splits,labels)):
        if split=="fit":index.setdefault(pert,[]).append(i)
    maximum_error=0.0;encoder_t=torch.tensor(encoder,device=device)
    squared_full=0.;squared_reconstructed_error=0.
    for i,pert in enumerate(source.perts["fit"]):
        chosen=_select_even_rows(np.array(index[pert],np.int64),192)
        n=len(chosen);rows[i,:n]=chosen
        np.testing.assert_array_equal(source.masks_fit[i],np.arange(192)<n)
        genes=np.array(residual[chosen],np.float32)
        coeff=(torch.tensor(genes,device=device)@encoder_t).cpu().numpy()
        reconstructed=((coeff@svd)-m64)/s64
        maximum_error=max(maximum_error,float(np.max(np.abs(reconstructed-source.bags_fit[i,:n]))))
        squared_full+=float(np.square(coeff.astype(np.float64)).sum())
        squared_reconstructed_error+=float(np.square(
            coeff.astype(np.float64)-(coeff@svd)@svd.T).sum())
        bag210[i,:n]=(coeff-m210)/s210
        bag5000[i,:n]=(genes-m5000)/s5000
    if maximum_error>2e-3:
        raise RuntimeError("210-to64 projection mismatch: "+str(maximum_error))
    np.savez_compressed(out/"input_transforms.npz",coefficient_encoder=encoder,svd64=svd,
        selected_rows=rows,selected_cell_ids=cell_ids[rows.clip(min=0)],
        valid_mask=source.masks_fit,mean210=m210,std210=s210,
        mean5000=m5000,std5000=s5000,mean64=m64,std64=s64)
    diagnostics={"same_selected_cells":True,"cell_count":int(source.masks_fit.sum()),
        "projection210_to_frozen64_max_abs_error":maximum_error,
        "fit_aggregate_coeff_energy_retained64":float((singular[:64]**2).sum()/(singular**2).sum()),
        "selected_cell_coeff_energy_retained64":1-squared_reconstructed_error/squared_full,
        "normalization":"Column mean/std of FIT perturbation-level targets in each input space; floor1e-6; padded cells remain zero",
        "bag_bytes":{"svd64":source.bags_fit.nbytes,"coeff210":bag210.nbytes,"gene5000":bag5000.nbytes},
        "coefficient_projection_ridge":COEFF_ENCODER_RIDGE}
    base.write_json(out/"input_diagnostics.json",diagnostics);emit("INPUT_DIAGNOSTICS",diagnostics)
    return {"svd64":source.bags_fit,"coeff210":bag210,"gene5000":bag5000}

@torch.no_grad()
def keys_for(model, identity, bag, mask):
    return torch.cat([model(identity[s:s+256],bag[s:s+256],mask[s:s+256])[0]
                      for s in range(0,len(identity),256)])

def train_teacher(arm, bag_np, source, out, device):
    start=time.monotonic();base.seed_all(SEED)
    model=InputTeacher(bag_np.shape[-1]).to(device)
    # Confirm input widening did not reinitialize common attention/MLP parameters.
    base.seed_all(SEED);reference=PrivilegedTeacher(64,128)
    for name,value in reference.state_dict().items():
        if name!="response_encoder.0.weight":
            torch.testing.assert_close(value,model.state_dict()[name].cpu(),rtol=0,atol=0)
    del reference
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    identity=torch.tensor(source.identity["fit"],device=device)
    bag=torch.as_tensor(bag_np,device=device);mask=torch.tensor(source.masks_fit,device=device)
    coeff=torch.tensor(source.coeff["fit"],device=device)
    mean=torch.tensor(source.coefficient_mean,device=device)
    std=torch.tensor(source.coefficient_std,device=device)
    coeff_z=(coeff-mean)/std
    decoder=torch.tensor(source.decoder,device=device);matched=torch.tensor(source.matched_fit,device=device)
    gen=torch.Generator(device=device).manual_seed(SEED+91)
    best=None;history=[];n=len(identity)
    for epoch in range(1,41):
        model.eval()
        with torch.no_grad():lagged=keys_for(model,identity,bag,mask).detach()
        model.train();order=torch.randperm(n,generator=gen,device=device);losses=[]
        for st in range(0,n,128):
            idx=order[st:st+128];key,pred_z=model(identity[idx],bag[idx],mask[idx])
            pred=pred_z*std+mean
            logits=key@lagged.T/.10
            logits[torch.arange(len(idx),device=device),idx]=-1e9
            retr=torch.softmax(logits,1)@coeff
            parts=(F.mse_loss(pred_z,coeff_z[idx]),F.mse_loss(pred@decoder.T,matched[idx]),
                F.mse_loss((retr-mean)/std,coeff_z[idx]),.2*(1-base.rowcorr_t(retr,coeff[idx]).mean()))
            loss=sum(parts)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite teacher loss")
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            losses.append([float(x.detach()) for x in parts])
        if epoch==1 or epoch%5==0:
            model.eval()
            with torch.no_grad():
                keys=keys_for(model,identity,bag,mask)
                logits=keys@keys.T/.10;logits.fill_diagonal_(-1e9)
                retr=torch.softmax(logits,1)@coeff
                score=float(base.rowcorr_t(retr,coeff).mean())
            row={"epoch":epoch,"fit_loo_coeff_rowcorr":score,
                "loss_parts_mean":np.mean(losses,0).tolist(),"elapsed_seconds":time.monotonic()-start}
            history.append(row);emit("TEACHER",{"arm":arm,**row})
            if best is None or score>best["score"]:
                best={"score":score,"epoch":epoch,"state":copy.deepcopy(
                    {k:v.detach().cpu() for k,v in model.state_dict().items()})}
    model.load_state_dict(best["state"]);model.eval()
    keys=keys_for(model,identity,bag,mask).cpu().numpy()
    folder=out/arm;folder.mkdir(exist_ok=True)
    torch.save({"state_dict":best["state"],"input_dim":bag_np.shape[-1],
        "epoch":best["epoch"]},folder/"teacher.pt")
    np.save(folder/"teacher_keys.npy",keys)
    meta={"selected_epoch":best["epoch"],"fit_loo_coeff_rowcorr":best["score"],
        "history":history,"parameter_count":sum(p.numel() for p in model.parameters()),
        "seconds":time.monotonic()-start,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
        "selection":"Original FIT LOO rule; no TUNE/HOLD response cells",
        "common_initial_weights_exactly_equal":True}
    reloaded=InputTeacher(bag_np.shape[-1]).to(device)
    reloaded.load_state_dict(torch.load(folder/"teacher.pt",map_location=device,weights_only=True)["state_dict"])
    reloaded.eval()
    replay=keys_for(reloaded,identity,bag,mask).cpu().numpy()
    replay_error=float(np.max(np.abs(replay-keys)))
    if replay_error>1e-6:raise RuntimeError("Saved teacher replay mismatch")
    meta["saved_teacher_replay_max_error"]=replay_error
    base.write_json(folder/"teacher.json",meta)
    del reloaded,model,opt,bag,identity,mask,lagged
    torch.cuda.empty_cache()
    return keys,meta

def student(arm, keys, data, out):
    base.seed_all(SEED+23);model=DirectMILStudent(176).to(data["device"])
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    gen=torch.Generator(device=data["device"]).manual_seed(SEED+29)
    data=dict(data,keys=F.normalize(torch.tensor(keys,device=data["device"]),dim=1))
    history=[]
    for epoch in range(1,17):
        model.train()
        order=torch.randperm(len(data["memory"]),generator=gen,device=data["device"])
        losses=[]
        for st in range(0,len(order),128):
            idx=order[st:st+128]
            q,z,z_fit=panel.representations(model,"aligned_legacy",data,"fit",idx)
            logits=panel.retrieval_logits(q,z,z_fit,data["keys"],self_idx=idx)
            pred=F.softmax(logits,1)@data["memory"]
            loss=F.mse_loss(pred,data["memory"][idx])+.2*(1-base.rowcorr_t(pred,data["memory"][idx]).mean())+(
                1-F.cosine_similarity(q,data["keys"][idx],dim=1).mean())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()))
        history.append({"epoch":epoch,"loss":float(np.mean(losses))})
    model.eval();folder=out/arm;folder.mkdir(exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"epoch":16},folder/"student.pt")
    for s in ("tune","hold"):
        pred=panel.predict(model,"aligned_legacy",data,s)
        np.savez_compressed(folder/(s+".npz"),**pred)
    with np.load(folder/"tune.npz",allow_pickle=False) as z:
        tune=float(panel.pearson_delta(z["gene_delta"],data["truth_tune"]))
    result={"arm":arm,"tune_PD":tune,"student_epoch":16,
        "student_sha256":base.sha(folder/"student.pt"),"teacher_keys_sha256":base.sha(folder/"teacher_keys.npy"),
        "student_history":history}
    base.write_json(folder/"result.json",result);emit("STUDENT_TUNE",result)
    # Reload saved weights and recompute both prediction arrays before scoring HOLD.
    reloaded=DirectMILStudent(176).to(data["device"])
    reloaded.load_state_dict(torch.load(folder/"student.pt",map_location=data["device"],weights_only=True)["state_dict"])
    errors={}
    for s in ("tune","hold"):
        actual=panel.predict(reloaded,"aligned_legacy",data,s)
        with np.load(folder/(s+".npz"),allow_pickle=False) as z:
            for k in ("gene_delta","coefficients","student_query"):
                e=float(np.max(np.abs(actual[k]-z[k])));errors[s+"/"+k]=e
                if e>1e-6:raise RuntimeError("Saved student replay mismatch")
    base.write_json(folder/"student_verification.json",errors)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    if platform.node()!="mantra-rico-l4" or not torch.cuda.is_available():
        raise RuntimeError("This ablation requires the authorized mantra-rico-l4 CUDA host")
    torch.set_num_threads(1)
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    protocol={"arms":ARMS,"base_commit":BASE_COMMIT,"seed":SEED,
        "teacher_epochs":40,"teacher_selection":"FIT LOO coefficient row correlation, epochs1,5,10,...40; original frozen policy",
        "student_epochs":16,"student_selection":"Fixed candidate epoch16; no new hyperparameter search",
        "arm_selection":"Maximum TUNE PearsonDelta after all three arms; report every HOLD without selecting on HOLD",
        "changed":"Cell input space and first response-encoder input width; per-coordinate scaling uses FIT aggregates in that space",
        "unchanged":"Same selected FIT cells, Family64 identity, 256 hidden,128 latent,4 heads,teacher objective/optimizer/batches, student input176, student objective/optimizer/batches,raw FIT memory,decoder,control shift,scoring",
        "baseline":"Reuse hash-pinned frozen64 teacher; retrain canonical student16 and require baseline parity",
        "initialization":"Common teacher weights exactly shared; new input weights initialized separately with fixed seed and width-appropriate fan-in",
        "HOLD_labels_used_to_select":False,"single_seed_screen":True}
    base.write_json(out/"protocol.json",protocol)
    source,data=prepare(out)
    # Canonical downstream replay first: this checkpoint was previously TUNE-selected.
    folder=out/"svd64";folder.mkdir()
    cached_keys=np.load(CACHE/"teacher_keys.npy")
    np.save(folder/"teacher_keys.npy",cached_keys)
    result64=student("svd64",cached_keys,data,out)
    if abs(result64["tune_PD"]-.34798872555138527)>2e-6:
        raise RuntimeError("Canonical TUNE baseline did not reproduce")
    inputs=additional_inputs(source,out,data["device"])
    identity=torch.tensor(source.identity["fit"],device=data["device"])
    mask=torch.tensor(source.masks_fit,device=data["device"])
    original=PrivilegedTeacher(64,128).to(data["device"])
    original.load_state_dict(torch.load(CACHE/"teacher.pt",map_location=data["device"],weights_only=False)["state_dict"])
    original.eval()
    replay=keys_for(original,identity,torch.tensor(inputs["svd64"],device=data["device"]),mask)
    error=float(np.max(np.abs(replay.cpu().numpy()-cached_keys)))
    if error>1e-6:raise RuntimeError("Frozen64 teacher/cell replay drift: "+str(error))
    base.write_json(folder/"teacher_verification.json",{"max_error":error,"cached_teacher_sha256":base.sha(CACHE/"teacher.pt")})
    teacher_meta=panel.read_json(CACHE/"teacher_metadata.json")
    base.write_json(folder/"teacher.json",teacher_meta)
    del original,replay,identity,mask
    rows=[result64]
    for arm in ("coeff210","gene5000"):
        torch.cuda.reset_peak_memory_stats()
        keys,meta=train_teacher(arm,inputs[arm],source,out,data["device"])
        row=student(arm,keys,data,out)
        row["teacher_selected_epoch"]=meta["selected_epoch"]
        rows.append(row)
        base.write_json(out/"progress.json",rows)
    selected=max(rows,key=lambda r:r["tune_PD"])["arm"]
    base.write_json(out/"tune_freeze.json",{"selected":selected,"results":rows,"HOLD_truth_opened":False})
    with np.load(source.scoring_path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["perts_hold"].astype(str),source.perts["hold"])
        truth=np.asarray(z["global_delta_hold"],np.float32)
    baseline=None
    for row in rows:
        with np.load(out/row["arm"]/"hold.npz",allow_pickle=False) as z:
            scores=panel.pearson_rows(z["gene_delta"],truth)
            row["hold_PD"]=float(panel.pearson_delta(z["gene_delta"],truth))
        if baseline is None:
            baseline=scores
            if abs(row["hold_PD"]-.574751385138619)>2e-6:
                raise RuntimeError("Canonical HOLD score parity failed")
        diff=scores-baseline
        rng=np.random.default_rng(98721)
        means=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(1)
        row["hold_delta_vs64"]=float(diff.mean())
        row["paired_perturbation_bootstrap_ci95"]=np.quantile(means,[.025,.975]).tolist()
        base.write_json(out/row["arm"]/"result.json",row)
        emit("FINAL_ARM",row)
    base.write_json(out/"results.json",{"selected_on_TUNE":selected,"rows":rows,
        "scope":"One matched student/teacher seed. Bootstrap covers perturbations only; not seed or model-selection uncertainty."})
    emit("COMPLETE",{"selected_on_TUNE":selected,"out":str(out)})

if __name__=="__main__":main()
