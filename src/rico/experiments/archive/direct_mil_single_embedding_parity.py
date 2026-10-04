"""Exact parity test: replace explicit family-weighted score sum with one cosine.

Frozen K=1 student:
- 176D input, raw coefficient memory
- train family weight 0, train temperature .06
- 8 epochs
Reference inference:
  cos(q,k)/.20 + 4*cos(Fq,Fk)
Single-embedding inference:
  z=[sqrt(5)*normalize(latent); 2*normalize(Family64)]
  logits=cos(zq,zk)/(1/9)
These are analytically identical.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from rico.eval.metrics import pearson_delta
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.domain.archive.direct_mil import DirectMILStudent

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
    _,keys_np,_=base.teacher_bank(data,device)
    keys=F.normalize(torch.as_tensor(keys_np,device=device),dim=1)
    fam_fit=F.normalize(torch.as_tensor(family["fit"],device=device),dim=1)
    memory=torch.as_tensor(np.asarray(data.coeff["fit"],np.float32),device=device)
    coeff=torch.as_tensor(data.coeff["fit"],device=device)
    x=torch.as_tensor(feat["fit"],device=device)

    base.seed_all(base.SEED+23)
    model=DirectMILStudent(176).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    gen=torch.Generator(device=device);gen.manual_seed(base.SEED+29)
    fam=torch.as_tensor(family["fit"],device=device)
    for epoch in range(1,9):
        order=torch.randperm(len(x),generator=gen,device=device)
        for st in range(0,len(x),base.BATCH):
            idx=order[st:st+base.BATCH]
            ident=model(x[idx])
            logits=base.logits(
                ident,keys,fam[idx],fam,
                temperature=.06,family_weight=0.0,self_idx=idx,
            )
            pred=base.readout(logits,memory)
            loss=F.mse_loss(pred,coeff[idx]) + .20*(1-base.rowcorr_t(pred,coeff[idx]).mean()) + (1-F.cosine_similarity(ident,keys[idx],dim=1).mean())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP);opt.step()

    model.eval()
    result={}
    with torch.no_grad():
        for split in ("tune","hold"):
            q=F.normalize(model(torch.as_tensor(feat[split],device=device)),dim=1)
            fq=F.normalize(torch.as_tensor(family[split],device=device),dim=1)

            # Existing two-channel scorer.
            old_logits=(q@keys.T)/.20 + 4.0*(fq@fam_fit.T)

            # Single product-space embedding and one cosine.
            zq=torch.cat((np.sqrt(5.0)*q,2.0*fq),dim=1)
            zk=torch.cat((np.sqrt(5.0)*keys,2.0*fam_fit),dim=1)
            zq=F.normalize(zq,dim=1);zk=F.normalize(zk,dim=1)
            new_logits=(zq@zk.T)/(1.0/9.0)

            old_pred=torch.softmax(old_logits,1)@memory
            new_pred=torch.softmax(new_logits,1)@memory
            old_np=old_pred.cpu().numpy().astype(np.float32)
            new_np=new_pred.cpu().numpy().astype(np.float32)
            shift=data.shift_tune_pred if split=="tune" else data.shift_hold_pred
            old_gene=np.asarray(old_np@data.decoder.T+shift,np.float32)
            new_gene=np.asarray(new_np@data.decoder.T+shift,np.float32)

            result[f"{split}_logit_max_abs_diff"]=float((old_logits-new_logits).abs().max().cpu())
            result[f"{split}_coeff_max_abs_diff"]=float(np.max(np.abs(old_np-new_np)))
            result[f"{split}_gene_max_abs_diff"]=float(np.max(np.abs(old_gene-new_gene)))
            if split=="tune":
                result["old_tune_PearsonDelta"]=float(pearson_delta(old_gene,data.truth_tune))
                result["single_embedding_tune_PearsonDelta"]=float(pearson_delta(new_gene,data.truth_tune))
            else:
                with np.load(base.BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
                    truth=np.asarray(z["global_delta_hold"],np.float32)
                result["old_hold_PearsonDelta"]=float(pearson_delta(old_gene,truth))
                result["single_embedding_hold_PearsonDelta"]=float(pearson_delta(new_gene,truth))

    result.update({
        "K":1,
        "epochs":8,
        "reference_formula":"cos(q,k)/0.20 + 4*cos(Fq,Fk)",
        "single_embedding":"concat(sqrt(5)*normalize(q), 2*normalize(F)); cosine temperature=1/9",
        "explicit_family_score_at_inference":False,
    })
    print("SINGLE_EMBEDDING_PARITY",json.dumps(result,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
