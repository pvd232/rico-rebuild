"""Quick nonlinear h_i fusion sweep for the self-attention MIL teacher.

Everything downstream is fixed to the K=1 paper student/scorer:
- 176D student input;
- raw coefficient memory;
- train family weight 0, train temperature .06;
- inference family weight 4, temperature .20, full support.
Only the teacher fusion h_i changes.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.eval.metrics import pearson_delta
from rico.experiments.archive import direct_mil_1500_clean_recovery as base
from rico.experiments.archive.direct_mil_1500_semantic_sweep import MultiPrototypeStudent

EXP=Path("/home/machina/rico-controlstate-stopping-experiment")
SOURCE=EXP/"direct_mil_1500_clean_recovery"
OUT=EXP/"direct_mil_hi_fusion_sweep"

MODES=("add","gated_add","film","concat_mlp","mul_gate")
TEACHER_EPOCHS=12
STUDENT_EPOCHS=8

class FusionTeacher(nn.Module):
    def __init__(self, identity_dim:int, mode:str):
        super().__init__()
        self.mode=mode
        self.identity_query=nn.Sequential(
            nn.Linear(identity_dim,base.HIDDEN),nn.SiLU(),
            nn.Linear(base.HIDDEN,base.LATENT),
        )
        self.response_encoder=nn.Sequential(
            nn.Linear(64,base.HIDDEN),nn.SiLU(),nn.LayerNorm(base.HIDDEN),
            nn.Linear(base.HIDDEN,base.LATENT),
        )
        if mode=="gated_add":
            self.gate=nn.Linear(base.LATENT*2,base.LATENT)
        elif mode=="film":
            self.gamma=nn.Linear(base.LATENT,base.LATENT)
            self.beta=nn.Linear(base.LATENT,base.LATENT)
        elif mode=="concat_mlp":
            self.fuse=nn.Sequential(
                nn.Linear(base.LATENT*2,base.HIDDEN),nn.SiLU(),
                nn.Linear(base.HIDDEN,base.LATENT),
            )
        elif mode=="mul_gate":
            self.mult=nn.Linear(base.LATENT,base.LATENT)
            self.pre_ln=nn.LayerNorm(base.LATENT)

        self.attn_v=nn.Linear(base.LATENT,base.LATENT)
        self.attn_w=nn.Linear(base.LATENT,1,bias=False)
        self.context=nn.MultiheadAttention(base.LATENT,4,batch_first=True)
        self.context_ln=nn.LayerNorm(base.LATENT)
        self.head=nn.Sequential(
            nn.LayerNorm(base.LATENT),
            nn.Linear(base.LATENT,base.HIDDEN),nn.SiLU(),
            nn.Linear(base.HIDDEN,210),
        )

    def fuse_hi(self,cell_h:torch.Tensor,identity_h:torch.Tensor)->torch.Tensor:
        q=identity_h[:,None,:].expand(-1,cell_h.shape[1],-1)
        if self.mode=="add":
            return cell_h+q
        if self.mode=="gated_add":
            g=torch.sigmoid(self.gate(torch.cat((cell_h,q),dim=-1)))
            return cell_h+g*q
        if self.mode=="film":
            gamma=1.0+0.5*torch.tanh(self.gamma(identity_h))[:,None,:]
            beta=self.beta(identity_h)[:,None,:]
            return gamma*cell_h+beta
        if self.mode=="concat_mlp":
            return cell_h+self.fuse(torch.cat((cell_h,q),dim=-1))
        if self.mode=="mul_gate":
            mult=1.0+torch.tanh(self.mult(identity_h))[:,None,:]
            return self.pre_ln(cell_h*mult+q)
        raise ValueError(self.mode)

    def forward(self,identity,bag,mask):
        cell_h=self.response_encoder(bag)
        identity_h=self.identity_query(identity)
        value_h=self.fuse_hi(cell_h,identity_h)
        context,_=self.context(
            value_h,value_h,value_h,
            key_padding_mask=~mask,need_weights=False,
        )
        value_h=self.context_ln(value_h+context)
        logits=self.attn_w(torch.tanh(self.attn_v(value_h))).squeeze(-1)
        logits=logits.masked_fill(~mask,-1e9)
        weights=torch.softmax(logits,dim=1)
        pooled=torch.sum(weights[:,:,None]*value_h,dim=1)
        return F.normalize(pooled,dim=1),self.head(pooled)

def train_teacher(mode,data,device):
    base.seed_all(base.SEED)
    model=FusionTeacher(data.identity["fit"].shape[1],mode).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    identity=torch.as_tensor(data.identity["fit"],device=device)
    bag=torch.as_tensor(data.bags_fit,device=device)
    mask=torch.as_tensor(data.masks_fit,device=device)
    coeff=torch.as_tensor(data.coeff["fit"],device=device)
    mean=torch.as_tensor(data.coefficient_mean,device=device)
    std=torch.as_tensor(data.coefficient_std,device=device)
    coeff_z=(coeff-mean)/std
    decoder=torch.as_tensor(data.decoder,device=device)
    matched=torch.as_tensor(data.matched_fit,device=device)
    n=len(identity)
    gen=torch.Generator(device=device);gen.manual_seed(base.SEED+91)
    best=None

    for epoch in range(1,TEACHER_EPOCHS+1):
        model.eval()
        with torch.no_grad():
            bank=torch.cat([
                model(identity[st:min(st+256,n)],bag[st:min(st+256,n)],mask[st:min(st+256,n)])[0]
                for st in range(0,n,256)
            ]).detach()
        model.train()
        order=torch.randperm(n,generator=gen,device=device)
        for st in range(0,n,base.BATCH):
            idx=order[st:st+base.BATCH]
            key,pred_z=model(identity[idx],bag[idx],mask[idx])
            pred=pred_z*std+mean
            l=key@bank.T/0.10
            l[torch.arange(len(idx),device=device),idx]=-1e9
            retr=torch.softmax(l,1)@coeff
            loss=(
                F.mse_loss(pred_z,coeff_z[idx])
                +F.mse_loss(pred@decoder.T,matched[idx])
                +F.mse_loss((retr-mean)/std,coeff_z[idx])
                +0.20*(1.0-base.rowcorr_t(retr,coeff[idx]).mean())
            )
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP);opt.step()

        if epoch in (4,8,12):
            model.eval()
            with torch.no_grad():
                keys=torch.cat([
                    model(identity[st:min(st+256,n)],bag[st:min(st+256,n)],mask[st:min(st+256,n)])[0]
                    for st in range(0,n,256)
                ])
                l=keys@keys.T/0.10;l.fill_diagonal_(-1e9)
                retr=torch.softmax(l,1)@coeff
                score=float(base.rowcorr_t(retr,coeff).mean().cpu())
            print("HI_TEACHER",json.dumps({"mode":mode,"epoch":epoch,"fit_loo_coeff_rowcorr":score}),flush=True)
            if best is None or score>best["score"]:
                best={"score":score,"epoch":epoch,"state":copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})}
    model.load_state_dict(best["state"]);model.eval()
    with torch.no_grad():
        keys=np.concatenate([
            model(identity[st:min(st+256,n)],bag[st:min(st+256,n)],mask[st:min(st+256,n)])[0].cpu().numpy()
            for st in range(0,n,256)
        ]).astype(np.float32)
    return model,keys,best

def train_student(keys_np,feat,family,data,device):
    base.seed_all(base.SEED+23)
    model=MultiPrototypeStudent(176,1).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=base.LR,weight_decay=base.WD,fused=True)
    x=torch.as_tensor(feat["fit"],device=device)
    fam=torch.as_tensor(family["fit"],device=device)
    keys=torch.as_tensor(keys_np,device=device)
    coeff=torch.as_tensor(data.coeff["fit"],device=device)
    memory=coeff
    gen=torch.Generator(device=device);gen.manual_seed(base.SEED+29)
    for epoch in range(1,STUDENT_EPOCHS+1):
        order=torch.randperm(len(x),generator=gen,device=device)
        for st in range(0,len(x),base.BATCH):
            idx=order[st:st+base.BATCH]
            ident=model(x[idx])
            l=base.logits(ident,keys,fam[idx],fam,temperature=.06,family_weight=0.0,self_idx=idx)
            pred=base.readout(l,memory)
            loss=F.mse_loss(pred,coeff[idx])+0.20*(1.0-base.rowcorr_t(pred,coeff[idx]).mean())+(1.0-F.cosine_similarity(ident,keys[idx],dim=1).mean())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),base.GRAD_CLIP);opt.step()
    return model

def predict(model,keys_np,split,feat,family,data,device):
    model.eval()
    with torch.no_grad():
        ident=model(torch.as_tensor(feat[split],device=device))
        l=base.logits(
            ident,torch.as_tensor(keys_np,device=device),
            torch.as_tensor(family[split],device=device),
            torch.as_tensor(family["fit"],device=device),
            temperature=.20,family_weight=4.0,
        )
        cp=base.readout(l,torch.as_tensor(data.coeff["fit"],device=device),0).cpu().numpy().astype(np.float32)
    shift=data.shift_tune_pred if split=="tune" else data.shift_hold_pred
    gene=np.asarray(cp@data.decoder.T+shift,np.float32)
    return cp,gene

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
    tune_rows=[]; saved=[]
    for mode in MODES:
        _,keys,teacher_meta=train_teacher(mode,data,device)
        student=train_student(keys,feat,family,data,device)
        cp,gene=predict(student,keys,"tune",feat,family,data,device)
        row={
            "mode":mode,
            "teacher_epoch":teacher_meta["epoch"],
            "teacher_fit_loo_coeff_rowcorr":teacher_meta["score"],
            "tune_coeff_rowcorr":base.rowcorr_np(cp,data.coeff["tune"]),
            "tune_PearsonDelta":float(pearson_delta(gene,data.truth_tune)),
        }
        tune_rows.append(row);saved.append((mode,student.state_dict(),keys))
        print("HI_TUNE",json.dumps(row,sort_keys=True),flush=True)

    ranking=sorted(tune_rows,key=lambda x:x["tune_PearsonDelta"],reverse=True)
    print("HI_TUNE_FREEZE",json.dumps(ranking,sort_keys=True),flush=True)
    truth=np.load(base.BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False)["global_delta_hold"].astype(np.float32)
    by_mode={m:(state,keys) for m,state,keys in saved}
    hold=[]
    for row in ranking:
        state,keys=by_mode[row["mode"]]
        student=MultiPrototypeStudent(176,1).to(device);student.load_state_dict(state)
        _,gene=predict(student,keys,"hold",feat,family,data,device)
        h={**row,"hold_PearsonDelta":float(pearson_delta(gene,truth))}
        hold.append(h);print("HI_HOLD",json.dumps(h,sort_keys=True),flush=True)
    print("HI_FINAL",json.dumps({"ranking":ranking,"hold":hold,"selected":hold[0]},sort_keys=True),flush=True)

if __name__=="__main__":
    main()
