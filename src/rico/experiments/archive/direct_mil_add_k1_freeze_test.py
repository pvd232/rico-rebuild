"""Exact K=1 replay of additive h_i=c_i+q teacher fusion."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rico.eval.metrics import pearson_delta
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.direct_mil_1500_semantic_sweep import MultiPrototypeStudent
from rico.experiments.archive.direct_mil_hi_fusion_sweep import train_teacher

EXP=Path("/home/machina/rico-controlstate-stopping-experiment")
SOURCE=EXP/"direct_mil_1500_clean_recovery"

def main():
    device=torch.device("cuda")
    stack=SOURCE/"stack"
    data=base._load_data(
        stack_root=stack,
        scoring_path=base.BASE_ROOT/"global_control_scoring_truth.npz",
        teacher_root=SOURCE/"teacher1500",
        max_cells=base.MAX_CELLS,
        device=device,
    )
    family={s:np.asarray(data.identity[s],np.float32) for s in ("fit","tune","hold")}
    ppi=base.ppi112_features(stack/"family64.npz",SOURCE/"sources/ppi_union.npz")
    feat={s:np.concatenate((family[s],ppi[s]),1).astype(np.float32) for s in family}

    _,keys_np,tmeta=train_teacher("add",data,device)

    base.seed_all(base.SEED+23)
    model=MultiPrototypeStudent(176,1).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    x=torch.as_tensor(feat["fit"],device=device)
    fam=torch.as_tensor(family["fit"],device=device)
    keys=torch.as_tensor(keys_np,device=device)
    coeff=torch.as_tensor(data.coeff["fit"],device=device)
    gen=torch.Generator(device=device);gen.manual_seed(base.SEED+29)

    for epoch in range(1,9):
        order=torch.randperm(len(x),generator=gen,device=device)
        for st in range(0,len(x),base.BATCH):
            idx=order[st:st+base.BATCH]
            ident=model(x[idx])
            logits=base.logits(
                ident,keys,fam[idx],fam,
                temperature=.06,family_weight=0.0,self_idx=idx,
            )
            pred=base.readout(logits,coeff)
            loss=(
                F.mse_loss(pred,coeff[idx])
                +0.20*(1.0-base.rowcorr_t(pred,coeff[idx]).mean())
                +(1.0-F.cosine_similarity(ident,keys[idx],dim=1).mean())
            )
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP);opt.step()

    out={
        "K":1,
        "fusion":"add",
        "teacher_epoch":int(tmeta["epoch"]),
        "teacher_fit_loo_coeff_rowcorr":float(tmeta["score"]),
        "student_epochs":8,
        "train_family_weight":0.0,
        "train_temperature":0.06,
        "infer_family_weight":4.0,
        "infer_temperature":0.20,
    }
    model.eval()
    with torch.no_grad():
        for split in ("tune","hold"):
            ident=model(torch.as_tensor(feat[split],device=device))
            logits=base.logits(
                ident,keys,
                torch.as_tensor(family[split],device=device),fam,
                temperature=.20,family_weight=4.0,
            )
            cp=base.readout(logits,coeff,0).cpu().numpy().astype(np.float32)
            shift=data.shift_tune_pred if split=="tune" else data.shift_hold_pred
            gene=np.asarray(cp@data.decoder.T+shift,np.float32)
            if split=="tune":
                out["tune_coeff_rowcorr"]=base.rowcorr_np(cp,data.coeff["tune"])
                out["tune_PearsonDelta"]=float(pearson_delta(gene,data.truth_tune))
            else:
                with np.load(base.BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
                    truth=np.asarray(z["global_delta_hold"],np.float32)
                out["hold_PearsonDelta"]=float(pearson_delta(gene,truth))
    print("ADD_K1_RESULT",json.dumps(out,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
