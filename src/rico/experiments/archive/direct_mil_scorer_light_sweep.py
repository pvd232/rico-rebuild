"""Light broad scorer sweep on the frozen additive K=1 Direct-MIL student.

Only the retrieval scorer changes. The teacher, 176-D student, upstream 1500
stack, raw coefficient memory, and student checkpoint recipe are fixed.
FIT trains scorer parameters; TUNE selects scorer checkpoint; HOLD opens after
the TUNE ranking is frozen.
"""
from __future__ import annotations

import copy, json, math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.eval.metrics import pearson_delta
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.direct_mil_1500_semantic_sweep import MultiPrototypeStudent
from rico.experiments.archive.direct_mil_hi_fusion_sweep import train_teacher

EXP=Path("/home/machina/rico-controlstate-stopping-experiment")
SOURCE=EXP/"direct_mil_1500_clean_recovery"
OUT=EXP/"direct_mil_scorer_light_sweep"
EPOCHS=4
BATCH=128

def norm(x:torch.Tensor)->torch.Tensor:
    return F.normalize(x,dim=1)

def pair_cos(q,k):
    return norm(q)@norm(k).T

class LinearBlend(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Parameter(torch.tensor(5.0))
        self.b=nn.Parameter(torch.tensor(4.0))
        self.c=nn.Parameter(torch.tensor(0.0))
    def forward(self,q,k,qf,kf):
        l=pair_cos(q,k); f=pair_cos(qf,kf)
        return self.a*l+self.b*f+self.c*(l*f)

class ScalarResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,q,k,qf,kf):
        l=pair_cos(q,k); f=pair_cos(qf,kf)
        feat=torch.stack((l,f,l*f,torch.abs(l-f)),dim=-1)
        return 5.0*l+4.0*f+self.net(feat).squeeze(-1)

class LowRankLatent(nn.Module):
    """Family-free low-rank residual metric on the learned latent space."""
    def __init__(self,rank=16):
        super().__init__()
        self.u=nn.Parameter(torch.randn(128,rank)*0.01)
        self.v=nn.Parameter(torch.zeros(128,rank))
        self.scale=nn.Parameter(torch.tensor(1.0))
    def forward(self,q,k,qf,kf):
        qn=norm(q); kn=norm(k)
        base_logit=5.0*(qn@kn.T)
        residual=(qn@self.u)@(kn@self.v).T/math.sqrt(self.u.shape[1])
        return base_logit+self.scale*residual

class UnifiedProjection(nn.Module):
    """One learned cosine metric over latent + Family64; no explicit family term."""
    def __init__(self):
        super().__init__()
        self.qproj=nn.Linear(192,128,bias=False)
        self.kproj=nn.Linear(192,128,bias=False)
        with torch.no_grad():
            self.qproj.weight.zero_();self.kproj.weight.zero_()
            self.qproj.weight[:,:128].copy_(torch.eye(128))
            self.kproj.weight[:,:128].copy_(torch.eye(128))
    def forward(self,q,k,qf,kf):
        xq=torch.cat((norm(q),norm(qf)),1)
        xk=torch.cat((norm(k),norm(kf)),1)
        return 5.0*(norm(self.qproj(xq))@norm(self.kproj(xk)).T)

def train_student(data,feat,family,keys_np,device):
    base.seed_all(base.SEED+23)
    model=MultiPrototypeStudent(176,1).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    x=torch.as_tensor(feat["fit"],device=device)
    fam=torch.as_tensor(family["fit"],device=device)
    keys=torch.as_tensor(keys_np,device=device)
    coeff=torch.as_tensor(data.coeff["fit"],device=device)
    gen=torch.Generator(device=device);gen.manual_seed(base.SEED+29)
    for _ in range(8):
        order=torch.randperm(len(x),generator=gen,device=device)
        for st in range(0,len(x),base.BATCH):
            idx=order[st:st+base.BATCH]
            ident=model(x[idx])
            logits=base.logits(ident,keys,fam[idx],fam,temperature=.06,family_weight=0.0,self_idx=idx)
            pred=base.readout(logits,coeff)
            loss=(F.mse_loss(pred,coeff[idx])
                  +.20*(1.0-base.rowcorr_t(pred,coeff[idx]).mean())
                  +(1.0-F.cosine_similarity(ident,keys[idx],dim=1).mean()))
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP);opt.step()
    model.eval();return model

def eval_scorer(scorer,q,k,qf,kf,memory,data,split,device):
    scorer.eval()
    with torch.no_grad():
        logits=scorer(q,k,qf,kf)
        pred=torch.softmax(logits,1)@memory
    cp=pred.cpu().numpy().astype(np.float32)
    shift=data.shift_tune_pred if split=="tune" else data.shift_hold_pred
    gene=np.asarray(cp@data.decoder.T+shift,np.float32)
    return cp,gene

def main():
    device=torch.device("cuda")
    OUT.mkdir(parents=True,exist_ok=True)
    stack=SOURCE/"stack"
    data=base._load_data(
        stack_root=stack,
        scoring_path=base.BASE_ROOT/"global_control_scoring_truth.npz",
        teacher_root=SOURCE/"teacher1500",
        max_cells=base.MAX_CELLS,device=device,
    )
    family={s:np.asarray(data.identity[s],np.float32) for s in ("fit","tune","hold")}
    ppi=base.ppi112_features(stack/"family64.npz",SOURCE/"sources/ppi_union.npz")
    feat={s:np.concatenate((family[s],ppi[s]),1).astype(np.float32) for s in family}
    _,keys_np,tmeta=train_teacher("add",data,device)
    student=train_student(data,feat,family,keys_np,device)

    with torch.no_grad():
        q={s:student(torch.as_tensor(feat[s],device=device)).detach() for s in ("fit","tune","hold")}
    k=torch.as_tensor(keys_np,device=device)
    fam={s:torch.as_tensor(family[s],device=device) for s in ("fit","tune","hold")}
    memory=torch.as_tensor(np.asarray(data.coeff["fit"],np.float32),device=device)
    target=torch.as_tensor(data.coeff["fit"],device=device)

    # Fixed baseline.
    baseline=LinearBlend().to(device)
    for p in baseline.parameters(): p.requires_grad_(False)
    tune_cp,tune_gene=eval_scorer(baseline,q["tune"],k,fam["tune"],fam["fit"],memory,data,"tune",device)
    rows=[{
        "name":"fixed_baseline",
        "epoch":0,
        "tune_coeff_rowcorr":base.rowcorr_np(tune_cp,data.coeff["tune"]),
        "tune_PearsonDelta":float(pearson_delta(tune_gene,data.truth_tune)),
        "state":None,
    }]

    constructors={
        "learned_linear":LinearBlend,
        "scalar_residual_mlp":ScalarResidualMLP,
        "latent_lowrank_no_family":LowRankLatent,
        "unified_projection_no_explicit_family":UnifiedProjection,
    }
    for name,ctor in constructors.items():
        base.seed_all(base.SEED+401)
        scorer=ctor().to(device)
        opt=torch.optim.AdamW(scorer.parameters(),lr=3e-3,weight_decay=1e-4)
        best=None
        gen=torch.Generator(device=device);gen.manual_seed(base.SEED+402)
        for epoch in range(1,EPOCHS+1):
            scorer.train();order=torch.randperm(len(q["fit"]),generator=gen,device=device)
            for st in range(0,len(order),BATCH):
                idx=order[st:st+BATCH]
                logits=scorer(q["fit"][idx],k,fam["fit"][idx],fam["fit"])
                rr=torch.arange(len(idx),device=device);logits=logits.clone();logits[rr,idx]=-1e9
                pred=torch.softmax(logits,1)@memory
                loss=F.mse_loss(pred,target[idx])+.20*(1.0-base.rowcorr_t(pred,target[idx]).mean())
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(),5.0);opt.step()
            cp,gene=eval_scorer(scorer,q["tune"],k,fam["tune"],fam["fit"],memory,data,"tune",device)
            row={"name":name,"epoch":epoch,
                 "tune_coeff_rowcorr":base.rowcorr_np(cp,data.coeff["tune"]),
                 "tune_PearsonDelta":float(pearson_delta(gene,data.truth_tune))}
            print("SCORER_TUNE",json.dumps(row,sort_keys=True),flush=True)
            if best is None or row["tune_PearsonDelta"]>best["tune_PearsonDelta"]:
                best={**row,"state":copy.deepcopy({kk:vv.detach().cpu() for kk,vv in scorer.state_dict().items()})}
        rows.append(best)

    ranking=sorted([{k:v for k,v in r.items() if k!="state"} for r in rows],
                   key=lambda z:z["tune_PearsonDelta"],reverse=True)
    print("SCORER_TUNE_FREEZE",json.dumps(ranking,sort_keys=True),flush=True)

    # First HOLD truth access.
    with np.load(base.BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
        truth_hold=np.asarray(z["global_delta_hold"],np.float32)
    holds=[]
    row_map={r["name"]:r for r in rows}
    for rank in ranking:
        name=rank["name"]
        if name=="fixed_baseline":
            scorer=LinearBlend().to(device)
            with torch.no_grad(): scorer.a.fill_(5.0);scorer.b.fill_(4.0);scorer.c.zero_()
        else:
            scorer=constructors[name]().to(device);scorer.load_state_dict(row_map[name]["state"])
        cp,gene=eval_scorer(scorer,q["hold"],k,fam["hold"],fam["fit"],memory,data,"hold",device)
        h={**rank,"hold_PearsonDelta":float(pearson_delta(gene,truth_hold))}
        holds.append(h);print("SCORER_HOLD",json.dumps(h,sort_keys=True),flush=True)

    final={"teacher":tmeta,"ranking":ranking,"hold":holds,"selected":holds[0],
           "k":1,"student_epochs":8,"note":"scorer-only light broad sweep"}
    (OUT/"summary.json").write_text(json.dumps(final,indent=2,sort_keys=True)+"\n")
    print("SCORER_FINAL",json.dumps(final,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
