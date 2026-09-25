"""Clean end-to-end perturbation-identity experiment.

Compares four perturbation identity paths under the same Hopfield retrieval objective:
1) frozen grouped-ridge Family64 baseline,
2) per-prior MLPs -> Fusion MLP,
3) the same learned identity plus a soft biological pairwise bias over the full FIT bank,
4) the same learned identity plus one-hop PPI GraphSAGE before Hopfield.

No hard biological candidate mask is used. HOLD is evaluated only after TUNE selects
the architecture/checkpoint/inference configuration.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rico.config import ResponseTargetBundleConfig
from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.graph_svd_impute import frozen_descriptor_blocks
from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict, _row_correlation_mean
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build


SEED=123457
SOURCES=("gene_family","ppi_spectral","grn_ppr_src","corum")


def rowcorr(a: np.ndarray,b: np.ndarray)->float:
    aa=a-a.mean(1,keepdims=True); bb=b-b.mean(1,keepdims=True)
    return float(np.mean(np.sum(aa*bb,1)/np.maximum(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1),1e-8)))


def row_l2(x: np.ndarray)->np.ndarray:
    x=np.asarray(x,dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)


def load_ppi_edges(prod: Path, n_nodes: int)->np.ndarray:
    receipt=prod/".viper/runtime/01M2R0CPTFWHVPE9AMJ3ZQ4BBV.2.build_ppi_union.result.json"
    if not receipt.exists():
        matches=sorted((prod/".viper/runtime").glob("*build_ppi_union.result.json"))
        if not matches: raise FileNotFoundError("no build_ppi_union receipt")
        receipt=matches[0]
    payload=json.loads(receipt.read_text())
    rel=payload["invocation"]["context"]["outputs"]["edges"]
    path=prod/rel
    if not path.exists(): raise FileNotFoundError(path)
    with np.load(path,allow_pickle=False) as z:
        a=np.asarray(z["row_a"],dtype=np.int64)
        b=np.asarray(z["row_b"],dtype=np.int64)
    good=(a>=0)&(b>=0)&(a<n_nodes)&(b<n_nodes)&(a!=b)
    pairs=np.stack([np.minimum(a[good],b[good]),np.maximum(a[good],b[good])],1)
    pairs=np.unique(pairs,axis=0)
    return np.concatenate([pairs,pairs[:,::-1]],axis=0).astype(np.int64)


class SourceEncoder(nn.Module):
    def __init__(self,d:int):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.LayerNorm(64),nn.Linear(64,32),nn.GELU())
    def forward(self,x): return self.net(x)


class FusionIdentity(nn.Module):
    def __init__(self,widths:dict[str,int]):
        super().__init__()
        self.sources=nn.ModuleDict({s:SourceEncoder(widths[s]) for s in SOURCES})
        self.fuse=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.LayerNorm(128),nn.Linear(128,64),nn.LayerNorm(64))
    def forward(self,views:dict[str,torch.Tensor])->torch.Tensor:
        return self.fuse(torch.cat([self.sources[s](views[s]) for s in SOURCES],1))


class OneHopSAGE(nn.Module):
    def __init__(self):
        super().__init__()
        self.update=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.LayerNorm(64))
    def forward(self,z:torch.Tensor,edge_src:torch.Tensor,edge_dst:torch.Tensor)->torch.Tensor:
        msg=torch.zeros_like(z)
        deg=torch.zeros(z.shape[0],device=z.device,dtype=z.dtype)
        msg.index_add_(0,edge_dst,z[edge_src])
        deg.index_add_(0,edge_dst,torch.ones_like(edge_dst,dtype=z.dtype))
        msg=msg/deg[:,None].clamp_min(1.0)
        return self.update(torch.cat([z,msg],1))


class EndToEndIdentity(nn.Module):
    def __init__(self,widths:dict[str,int],mode:str):
        super().__init__()
        self.mode=mode
        self.bio=FusionIdentity(widths)
        self.graph=OneHopSAGE() if mode=="ppi_graph" else None
        self.hop=HopfieldEncoder(192,384,128)
        self.raw_beta=nn.Parameter(torch.full((4,),-4.0)) if mode=="soft_bias" else None

    @property
    def beta(self):
        if self.raw_beta is None:return None
        return F.softplus(self.raw_beta)

    def identities(self,views_all,split_rows,edge_src,edge_dst):
        z_all=self.bio(views_all)
        if self.graph is not None:
            z_all=self.graph(z_all,edge_src,edge_dst)
        z=F.layer_norm(z_all[split_rows],(64,))
        return 1.4*z

    def embed(self,c_r,z):
        return self.hop(torch.cat([c_r,z],1))


class FixedFamilyBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.hop=HopfieldEncoder(192,384,128)
    def embed(self,x): return self.hop(x)


def main():
    exp=Path("/home/machina/rico-controlstate-stopping-experiment")
    root=exp/"family64_compact_retune"/"r1e5_p0125"
    prod=Path("/home/machina/rico")
    out=exp/"e2e_bio_identity_clean"
    out.mkdir(parents=True,exist_ok=True)

    final_desc=root/"cluster64_gnn.npz"
    targets=root/"response_target_bundle.npz"
    meta=root/"response_target_bundle.json"
    ctrl=root/"ctrl19_holdout.npz"
    family_npz=root/"family64.npz"
    scoring=exp/"strict_fit_only_1500"/"global_control_scoring_truth.npz"
    catalog_path=prod/"inputs/regenerated/gene_catalog.json"
    graph_dir=Path("/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared")
    prior_paths={
      "gene_family":prod/"inputs/regenerated/priors/gene_family.npz",
      "ppi_spectral":prod/"inputs/regenerated/priors/ppi_spectral.npz",
      "grn_ppr_src":graph_dir/"grn_ppr_src.npz",
      "corum":prod/"inputs/regenerated/priors/corum.npz",
    }
    for p in (final_desc,targets,meta,ctrl,family_npz,scoring,catalog_path,*prior_paths.values()):
        if not p.exists(): raise FileNotFoundError(p)

    arrays=load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=final_desc,
        response_targets_path=targets,
        response_targets_metadata_path=meta,
    )
    feat,_=frozen_descriptor_blocks(final_desc)
    catalog=load_gene_catalog(catalog_path)
    n_all=len(catalog.genes)
    id_to_row={g.hgnc_id:i for i,g in enumerate(catalog.genes)}
    priors={s:load_prior_build(prior_paths[s],catalog=catalog) for s in SOURCES}
    with np.load(family_npz,allow_pickle=False) as z:
        ids={
          "fit":np.asarray(z["hgnc_ids_fit"]).astype(str),
          "tune":np.asarray(z["hgnc_ids_tune"]).astype(str),
          "hold":np.asarray(z["hgnc_ids_hold_proxy"]).astype(str),
        }
    rows={split:np.asarray([id_to_row[x] for x in ids[split]],dtype=np.int64) for split in ids}

    raw_all={s:np.asarray(priors[s].matrix,dtype=np.float32) for s in SOURCES}
    norm_all={}; widths={}
    for s in SOURCES:
        x=raw_all[s]
        mu=x[rows["fit"]].mean(0,keepdims=True)
        sd=np.maximum(x[rows["fit"]].std(0,keepdims=True),1e-6)
        norm_all[s]=np.nan_to_num((x-mu)/sd).astype(np.float32)
        widths[s]=x.shape[1]

    pair_evidence={}
    for split in ("fit","tune","hold"):
        ev=[]
        for s in SOURCES:
            q=row_l2(raw_all[s][rows[split]])
            k=row_l2(raw_all[s][rows["fit"]])
            ev.append((q@k.T).astype(np.float32))
        pair_evidence[split]=np.stack(ev,axis=2)

    edges=load_ppi_edges(prod,n_all)
    edge_src_np,edge_dst_np=edges[:,0],edges[:,1]

    with np.load(ctrl,allow_pickle=False) as z:
        ctrl_fit=np.asarray(z["ctrl19_fit"],dtype=np.float32)
        dec=np.asarray(z["cluster_decoder"],dtype=np.float32)
        pt=np.asarray(z["cluster_probability_tune"],dtype=np.float32)
        ph=np.asarray(z["cluster_probability_hold"],dtype=np.float32)
    fit_shift=np.asarray(arrays.gene_shift["fit"],dtype=np.float32)
    tune_shift_truth=np.asarray(arrays.gene_shift["tune"],dtype=np.float32)
    pred_ctrl_tune=(pt@dec).astype(np.float32)
    pred_ctrl_hold=(ph@dec).astype(np.float32)
    shift_rows=[]
    for lam in ResponseTargetBundleConfig().ridge_penalties:
        pred=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_tune,float(lam))
        shift_rows.append((float(lam),_row_correlation_mean(pred,tune_shift_truth)))
    shift_penalty=max(shift_rows,key=lambda x:x[1])[0]
    tune_shift_np=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_tune,shift_penalty)
    hold_shift_np=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_hold,shift_penalty)
    with np.load(scoring,allow_pickle=False) as z:
        tune_truth_np=np.asarray(z["global_delta_tune"],dtype=np.float32)
        hold_truth_np=np.asarray(z["global_delta_hold"],dtype=np.float32)

    device=torch.device("cuda")
    configure_reproducible_torch(SEED,device,fast_cuda=True)
    views_all={s:torch.as_tensor(norm_all[s],device=device) for s in SOURCES}
    row_t={s:torch.as_tensor(rows[s],device=device) for s in rows}
    edge_src=torch.as_tensor(edge_src_np,device=device)
    edge_dst=torch.as_tensor(edge_dst_np,device=device)
    pair_t={s:torch.as_tensor(pair_evidence[s],device=device) for s in pair_evidence}
    base_x={s:torch.as_tensor(np.asarray(feat[s],dtype=np.float32),device=device) for s in ("fit","tune","hold")}
    cr={s:base_x[s][:,:128] for s in base_x}
    values=torch.as_tensor(np.asarray(arrays.matched_delta["fit"],dtype=np.float32),device=device)
    coeff=torch.as_tensor(np.asarray(arrays.coefficient["fit"],dtype=np.float32),device=device)
    tune_shift=torch.as_tensor(tune_shift_np,device=device)
    hold_shift=torch.as_tensor(hold_shift_np,device=device)
    tune_truth=torch.as_tensor(tune_truth_np,device=device)
    hold_truth=torch.as_tensor(hold_truth_np,device=device)

    def centered_l2(x):
        y=x-x.mean(1,keepdim=True); return F.normalize(y,dim=1)
    util=centered_l2(coeff)@centered_l2(coeff).T
    util.fill_diagonal_(-1e9)
    top=torch.topk(util,k=min(1600,len(coeff)-1),dim=1)
    target=torch.zeros_like(util)
    target.scatter_(1,top.indices,F.softmax(top.values/.043,dim=1))
    target=target.detach()

    regimes=[
      ("adaptive_current",True,.055,.05,.40,.70),
      ("adaptive_moderate",True,.055,.04,.30,.70),
      ("fixed_035",False,.035,.05,.40,.70),
      ("fixed_055",False,.055,.05,.40,.70),
    ]
    topks=(400,800,1200,1600)

    def retrieve(q,k,bias,*,topk,reg):
        _,adaptive,temp,tmin,tmax,theta=reg
        sim=q@k.T
        if bias is not None: sim=sim+bias
        sel=torch.topk(sim,k=min(topk,sim.shape[1]),dim=1)
        if adaptive:
            mx=sel.values.max(1,keepdim=True).values
            tau=tmin+(tmax-tmin)*torch.sigmoid(25.0*(theta-mx))
        else:
            tau=torch.full((sel.values.shape[0],1),temp,device=device,dtype=sel.values.dtype)
        w=F.softmax(sel.values/tau,dim=1)
        dense=torch.zeros_like(sim); dense.scatter_(1,sel.indices,w)
        return dense

    def pd(pred,truth):
        a=pred-pred.mean(1,keepdim=True); b=truth-truth.mean(1,keepdim=True)
        return float(((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-8)).mean().cpu())

    variants=[
      {"name":"grouped_ridge_fixed","mode":"baseline"},
      {"name":"fusion_mlp","mode":"fusion"},
      {"name":"fusion_mlp_soft_bio_bias","mode":"soft_bias"},
      {"name":"fusion_mlp_ppi_graphsage","mode":"ppi_graph"},
    ]
    result_rows=[]; frozen={}

    for vi,cfg in enumerate(variants):
        configure_reproducible_torch(SEED+vi,device,fast_cuda=True)
        model=FixedFamilyBaseline().to(device) if cfg["mode"]=="baseline" else EndToEndIdentity(widths,cfg["mode"]).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3,fused=True)
        cps={}; hist=[]

        for epoch in range(1,91):
            model.train()
            if cfg["mode"]=="baseline":
                k=model.embed(base_x["fit"]); q=k; bio_bias=None
            else:
                zfit=model.identities(views_all,row_t["fit"],edge_src,edge_dst)
                k=model.embed(cr["fit"],zfit); q=k; bio_bias=None
                if cfg["mode"]=="soft_bias":
                    bio_bias=torch.einsum("qks,s->qk",pair_t["fit"],model.beta)
            logits=q@k.T
            if bio_bias is not None: logits=logits+bio_bias
            logits=logits/.041
            ii=torch.arange(len(coeff),device=device); logits[ii,ii]=-1e9
            loss=F.kl_div(F.log_softmax(logits,dim=1),target,reduction="batchmean")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            if epoch==1 or epoch%10==0:
                cps[epoch]={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
                hist.append({"epoch":epoch,"loss":float(loss.detach().cpu())})

        search=[]
        for epoch,state in cps.items():
            model.load_state_dict(state); model.eval()
            with torch.no_grad():
                if cfg["mode"]=="baseline":
                    k=model.embed(base_x["fit"]); tq=model.embed(base_x["tune"]); tbias=None
                else:
                    zfit=model.identities(views_all,row_t["fit"],edge_src,edge_dst)
                    zt=model.identities(views_all,row_t["tune"],edge_src,edge_dst)
                    k=model.embed(cr["fit"],zfit); tq=model.embed(cr["tune"],zt); tbias=None
                    if cfg["mode"]=="soft_bias":
                        tbias=torch.einsum("qks,s->qk",pair_t["tune"],model.beta)
                for topk in topks:
                    for reg in regimes:
                        W=retrieve(tq,k,tbias,topk=topk,reg=reg)
                        score=pd(W@values+tune_shift,tune_truth)
                        search.append({"epoch":epoch,"topk":topk,"regime":reg[0],"tune_pd":score})
        search.sort(key=lambda x:x["tune_pd"],reverse=True)
        best=search[0]
        frozen[cfg["name"]]={"state":cps[best["epoch"]],"best":best,"mode":cfg["mode"]}
        row={"name":cfg["name"],"mode":cfg["mode"],"best":best,"train_history":hist}
        if cfg["mode"]=="soft_bias":
            model.load_state_dict(cps[best["epoch"]]); row["beta"]=model.beta.detach().cpu().numpy().tolist()
        result_rows.append(row)
        print("E2E_BIO_IDENTITY_ROW",json.dumps({k:v for k,v in row.items() if k!="train_history"},sort_keys=True),flush=True)
        del model,opt; torch.cuda.empty_cache()

    result_rows.sort(key=lambda x:x["best"]["tune_pd"],reverse=True)
    winner=result_rows[0]
    win=frozen[winner["name"]]
    configure_reproducible_torch(SEED,device,fast_cuda=True)
    model=FixedFamilyBaseline().to(device) if win["mode"]=="baseline" else EndToEndIdentity(widths,win["mode"]).to(device)
    model.load_state_dict(win["state"]); model.eval()
    reg=next(r for r in regimes if r[0]==win["best"]["regime"])
    with torch.no_grad():
        if win["mode"]=="baseline":
            k=model.embed(base_x["fit"]); hq=model.embed(base_x["hold"]); hbias=None
        else:
            zfit=model.identities(views_all,row_t["fit"],edge_src,edge_dst)
            zh=model.identities(views_all,row_t["hold"],edge_src,edge_dst)
            k=model.embed(cr["fit"],zfit); hq=model.embed(cr["hold"],zh); hbias=None
            if win["mode"]=="soft_bias":
                hbias=torch.einsum("qks,s->qk",pair_t["hold"],model.beta)
        W=retrieve(hq,k,hbias,topk=win["best"]["topk"],reg=reg)
        hold_pd=pd(W@values+hold_shift,hold_truth)

    summary={
      "results":result_rows,
      "winner":winner,
      "hold_pd":hold_pd,
      "raw_symmetric_reference_hold":0.5728126425146555,
      "frozen_corrected_reference_hold":0.5742265340441273,
      "shift_penalty":shift_penalty,
      "ppi_directed_edges_after_dedup":int(len(edges)),
      "note":"Clean proposal-inspired identity study. Per-prior normalization/MLPs and fusion MLP are end-to-end. Soft-bias arm keeps full FIT memory bank. Graph arm uses one-hop binary undirected PPI mean aggregation. Same Hopfield objective and deployment-faithful TUNE selection for all arms. HOLD touched once for final TUNE winner."
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\\n")
    print("E2E_BIO_IDENTITY_FINAL",json.dumps(summary,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
