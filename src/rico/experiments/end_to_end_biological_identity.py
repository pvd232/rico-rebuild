"""Compare end-to-end biological identity encoders with and without graph structure.

The experiment follows the staged graph-encoder proposal:
1. grouped-ridge Family64 identity baseline;
2. per-prior MLPs -> Fusion MLP identity;
3. same learned identity with a soft biological compatibility bias over the full FIT bank;
4. same learned identity with one-hop PPI GraphSAGE;
5. GraphSAGE plus the soft compatibility bias.

All learned identities are trained through the same FIT-only retrieval objective. TUNE selects
checkpoint and inference regime. HOLD is evaluated only for the TUNE-selected arm.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from rico.config import ResponseTargetBundleConfig
from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.graph_svd_impute import frozen_descriptor_blocks
from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict, _row_correlation_mean
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build

SOURCES=("gene_family","ppi_spectral","grn_ppr_src","corum")
SEED=123457


def rowcorr_torch(a:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    aa=a-a.mean(1,keepdim=True);bb=b-b.mean(1,keepdim=True)
    return (aa*bb).sum(1)/(aa.norm(dim=1)*bb.norm(dim=1)).clamp_min(1e-8)


def centered_l2(x:torch.Tensor)->torch.Tensor:
    y=x-x.mean(1,keepdim=True)
    return F.normalize(y,dim=1)


def standardize_by_fit(values:np.ndarray,fit_rows:np.ndarray)->np.ndarray:
    mean=values[fit_rows].mean(0,keepdims=True)
    std=values[fit_rows].std(0,keepdims=True)
    std=np.where(std>1e-6,std,1.0)
    return np.nan_to_num((values-mean)/std).astype(np.float32)


def normalized_similarity(q:np.ndarray,k:np.ndarray)->np.ndarray:
    # Sparse route for wide binary/multihot priors.
    density=(np.count_nonzero(q)+np.count_nonzero(k))/max(1,q.size+k.size)
    if density<0.15:
        qs=sparse.csr_matrix(q)
        ks=sparse.csr_matrix(k)
        qn=np.sqrt(np.asarray(qs.multiply(qs).sum(1))).reshape(-1)
        kn=np.sqrt(np.asarray(ks.multiply(ks).sum(1))).reshape(-1)
        prod=(qs@ks.T).toarray().astype(np.float32)
        prod/=np.maximum(qn[:,None]*kn[None,:],1e-8)
        return prod
    q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-8)
    k=k/np.maximum(np.linalg.norm(k,axis=1,keepdims=True),1e-8)
    return (q@k.T).astype(np.float32)


def resolve_ppi_edges(prod:Path)->Path:
    receipts=sorted(
        (prod/".viper/runtime").glob("*build_ppi_union.result.json"),
        key=lambda p:p.stat().st_mtime,
        reverse=True,
    )
    for receipt in receipts:
        try:
            payload=json.loads(receipt.read_text())
            rel=payload["invocation"]["context"]["outputs"]["edges"]
            path=prod/rel
            if path.exists():
                return path
        except Exception:
            continue
    raise FileNotFoundError("no materialized accepted PPI edge artifact found")


class SourceEncoder(nn.Module):
    def __init__(self,width:int):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(width,64),nn.GELU(),nn.LayerNorm(64),nn.Dropout(0.10),
            nn.Linear(64,32),nn.GELU(),nn.Dropout(0.10),
        )
    def forward(self,x):return self.net(x)


class BiologicalIdentity(nn.Module):
    def __init__(self,widths:dict[str,int]):
        super().__init__()
        self.source=nn.ModuleDict({s:SourceEncoder(widths[s]) for s in SOURCES})
        self.fuse=nn.Sequential(
            nn.Linear(128,128),nn.GELU(),nn.LayerNorm(128),nn.Dropout(0.10),
            nn.Linear(128,64),nn.LayerNorm(64),
        )
    def forward(self,views:dict[str,torch.Tensor])->torch.Tensor:
        return self.fuse(torch.cat([self.source[s](views[s]) for s in SOURCES],1))


class GraphSAGE64(nn.Module):
    def __init__(self):
        super().__init__()
        self.update=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.LayerNorm(64))
    def forward(self,z:torch.Tensor,src:torch.Tensor,dst:torch.Tensor,degree:torch.Tensor)->torch.Tensor:
        msg=torch.zeros_like(z)
        msg.index_add_(0,dst,z[src])
        msg=msg/degree[:,None].clamp_min(1.0)
        return self.update(torch.cat([z,msg],1))


class LearnedIdentityRetriever(nn.Module):
    def __init__(
        self,widths:dict[str,int], *,
        graph:bool,
        bias:bool,
        edge_src:torch.Tensor,
        edge_dst:torch.Tensor,
        degree:torch.Tensor,
    ):
        super().__init__()
        self.identity=BiologicalIdentity(widths)
        self.graph_enabled=graph
        self.bias_enabled=bias
        self.graph=GraphSAGE64() if graph else None
        self.adapter=HopfieldEncoder(64,384,128)
        self.raw_beta=nn.Parameter(torch.zeros(5))
        self.register_buffer("edge_src",edge_src,persistent=False)
        self.register_buffer("edge_dst",edge_dst,persistent=False)
        self.register_buffer("degree",degree,persistent=False)

    @property
    def beta(self):
        # Soft biological evidence starts at exactly zero and is bounded so it cannot
        # dominate the learned compatibility before earning weight on FIT.
        return 0.02*torch.tanh(self.raw_beta)

    def all_identity(self,views_all:dict[str,torch.Tensor])->torch.Tensor:
        z=self.identity(views_all)
        if self.graph_enabled:
            z=self.graph(z,self.edge_src,self.edge_dst,self.degree)
        return z

    def embeddings(
        self,
        views_all:dict[str,torch.Tensor],
        rows:torch.Tensor,
    )->torch.Tensor:
        z=self.all_identity(views_all)
        return self.adapter(z[rows])


class LegacyRetriever(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=HopfieldEncoder(64,384,128)
    def embeddings(self,x):return self.adapter(x)


def build_ppi_topology(
    edges_path:Path,n_nodes:int,*,topk:int|None=None
)->tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    with np.load(edges_path,allow_pickle=False) as z:
        a=np.asarray(z["row_a"],dtype=np.int64)
        b=np.asarray(z["row_b"],dtype=np.int64)
    ok=(a>=0)&(b>=0)&(a!=b)&(a<n_nodes)&(b<n_nodes)
    a=a[ok];b=b[ok]
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    pairs,counts=np.unique(np.stack([lo,hi],1),axis=0,return_counts=True)
    if topk is not None:
        neighbors=[[] for _ in range(n_nodes)]
        for (u,v),count in zip(pairs.tolist(),counts.tolist(),strict=True):
            neighbors[u].append((v,count))
            neighbors[v].append((u,count))
        keep=set()
        for u,items in enumerate(neighbors):
            items.sort(key=lambda x:(-x[1],x[0]))
            for v,_ in items[:topk]:
                keep.add((min(u,v),max(u,v)))
        pairs=np.asarray(sorted(keep),dtype=np.int64)
        if pairs.size==0:
            pairs=np.empty((0,2),dtype=np.int64)
    src=np.concatenate([pairs[:,0],pairs[:,1]]).astype(np.int64)
    dst=np.concatenate([pairs[:,1],pairs[:,0]]).astype(np.int64)
    degree=np.bincount(dst,minlength=n_nodes).astype(np.float32)
    adj=np.zeros((n_nodes,n_nodes),dtype=np.float32)
    adj[pairs[:,0],pairs[:,1]]=1.0
    adj[pairs[:,1],pairs[:,0]]=1.0
    return src,dst,degree,adj


def make_bias_features(
    raw_views:dict[str,np.ndarray],
    query_rows:np.ndarray,
    fit_rows:np.ndarray,
    ppi_adj:np.ndarray,
    *,
    fit_self:bool,
    fit_stats:tuple[np.ndarray,np.ndarray]|None,
)->tuple[np.ndarray,tuple[np.ndarray,np.ndarray]]:
    blocks=[]
    for s in SOURCES:
        blocks.append(normalized_similarity(raw_views[s][query_rows],raw_views[s][fit_rows]))
    blocks.append(ppi_adj[np.ix_(query_rows,fit_rows)].astype(np.float32))
    x=np.stack(blocks,axis=2).astype(np.float32)
    if fit_self:
        n=min(x.shape[0],x.shape[1])
        mask=np.ones(x.shape[:2],dtype=bool)
        mask[np.arange(n),np.arange(n)]=False
        flat=x[mask]
        mean=flat.mean(0,keepdims=True)
        std=np.maximum(flat.std(0,keepdims=True),1e-5)
    else:
        if fit_stats is None:raise ValueError("fit_stats required")
        mean,std=fit_stats
    return ((x-mean.reshape(1,1,-1))/std.reshape(1,1,-1)).astype(np.float32),(mean,std)


def retrieve(
    compatibility:torch.Tensor,
    *,
    topk:int,
    adaptive:bool,
    temp:float,
    tmin:float,
    tmax:float,
    theta:float,
)->torch.Tensor:
    sel=torch.topk(compatibility,k=min(topk,compatibility.shape[1]),dim=1)
    if adaptive:
        mx=sel.values.max(1,keepdim=True).values
        tau=tmin+(tmax-tmin)*torch.sigmoid(25.0*(theta-mx))
    else:
        tau=torch.full((sel.values.shape[0],1),temp,device=compatibility.device,dtype=compatibility.dtype)
    w=F.softmax(sel.values/tau,dim=1)
    dense=torch.zeros_like(compatibility)
    dense.scatter_(1,sel.indices,w)
    return dense


def main()->None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--epochs",type=int,default=90)
    args=ap.parse_args()

    exp=Path("/home/machina/rico-controlstate-stopping-experiment")
    prod=Path("/home/machina/rico")
    root=exp/"family64_compact_retune"/"r1e5_p0125"
    out=exp/"end_to_end_biological_identity_corrected"
    out.mkdir(parents=True,exist_ok=True)
    graph_dir=Path("/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared")

    catalog=load_gene_catalog(prod/"inputs/regenerated/gene_catalog.json")
    n_nodes=len(catalog.genes)
    id_to_row={g.hgnc_id:i for i,g in enumerate(catalog.genes)}
    prior_paths={
        "gene_family":prod/"inputs/regenerated/priors/gene_family.npz",
        "ppi_spectral":prod/"inputs/regenerated/priors/ppi_spectral.npz",
        "grn_ppr_src":graph_dir/"grn_ppr_src.npz",
        "corum":prod/"inputs/regenerated/priors/corum.npz",
    }
    priors={s:load_prior_build(prior_paths[s],catalog=catalog) for s in SOURCES}
    raw_views={s:np.asarray(priors[s].matrix,dtype=np.float32) for s in SOURCES}

    with np.load(root/"family64.npz",allow_pickle=False) as z:
        split_ids={
            "fit":np.asarray(z["hgnc_ids_fit"]).astype(str),
            "tune":np.asarray(z["hgnc_ids_tune"]).astype(str),
            "hold":np.asarray(z["hgnc_ids_hold_proxy"]).astype(str),
        }
    accepted_descriptor,_=frozen_descriptor_blocks(root/"cluster64_gnn.npz")
    legacy_np={
        "fit":np.asarray(accepted_descriptor["fit"][:,128:192],dtype=np.float32),
        "tune":np.asarray(accepted_descriptor["tune"][:,128:192],dtype=np.float32),
        "hold":np.asarray(accepted_descriptor["hold"][:,128:192],dtype=np.float32),
    }
    rows_np={s:np.asarray([id_to_row[x] for x in ids],dtype=np.int64) for s,ids in split_ids.items()}
    fit_rows=rows_np["fit"]

    # Same FIT-only normalization family as grouped-ridge source preprocessing, but source-local.
    std_views={s:standardize_by_fit(raw_views[s],fit_rows) for s in SOURCES}
    widths={s:std_views[s].shape[1] for s in SOURCES}

    edges_path=resolve_ppi_edges(prod)
    src_full,dst_full,degree_full,ppi_adj=build_ppi_topology(edges_path,n_nodes)
    src_top20,dst_top20,degree_top20,_=build_ppi_topology(edges_path,n_nodes,topk=20)

    fit_bias_np,bias_stats=make_bias_features(raw_views,fit_rows,fit_rows,ppi_adj,fit_self=True,fit_stats=None)
    tune_bias_np,_=make_bias_features(raw_views,rows_np["tune"],fit_rows,ppi_adj,fit_self=False,fit_stats=bias_stats)
    hold_bias_np,_=make_bias_features(raw_views,rows_np["hold"],fit_rows,ppi_adj,fit_self=False,fit_stats=bias_stats)

    arrays=load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=root/"cluster64_gnn.npz",
        response_targets_path=root/"response_target_bundle.npz",
        response_targets_metadata_path=root/"response_target_bundle.json",
    )
    coeff_fit_np=np.asarray(arrays.coefficient["fit"],dtype=np.float32)
    values_fit_np=np.asarray(arrays.matched_delta["fit"],dtype=np.float32)

    with np.load(root/"ctrl19_holdout.npz",allow_pickle=False) as z:
        ctrl_fit=np.asarray(z["ctrl19_fit"],dtype=np.float32)
        decoder=np.asarray(z["cluster_decoder"],dtype=np.float32)
        pt=np.asarray(z["cluster_probability_tune"],dtype=np.float32)
        ph=np.asarray(z["cluster_probability_hold"],dtype=np.float32)
    pred_ctrl_tune=(pt@decoder).astype(np.float32)
    pred_ctrl_hold=(ph@decoder).astype(np.float32)
    fit_shift=np.asarray(arrays.gene_shift["fit"],dtype=np.float32)
    tune_shift_truth=np.asarray(arrays.gene_shift["tune"],dtype=np.float32)
    shift_rows=[]
    for lam in ResponseTargetBundleConfig().ridge_penalties:
        p=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_tune,float(lam))
        shift_rows.append((float(lam),_row_correlation_mean(p,tune_shift_truth)))
    shift_penalty=max(shift_rows,key=lambda x:x[1])[0]
    tune_shift_np=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_tune,shift_penalty)
    hold_shift_np=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_hold,shift_penalty)

    with np.load(exp/"strict_fit_only_1500"/"global_control_scoring_truth.npz",allow_pickle=False) as z:
        tune_truth_np=np.asarray(z["global_delta_tune"],dtype=np.float32)
        hold_truth_np=np.asarray(z["global_delta_hold"],dtype=np.float32)

    device=torch.device("cuda")
    configure_reproducible_torch(SEED,device,fast_cuda=True)
    views_all={s:torch.as_tensor(std_views[s],device=device) for s in SOURCES}
    rows={s:torch.as_tensor(v,device=device) for s,v in rows_np.items()}
    legacy={s:torch.as_tensor(v,device=device) for s,v in legacy_np.items()}
    topologies={
        "full":(
            torch.as_tensor(src_full,device=device),
            torch.as_tensor(dst_full,device=device),
            torch.as_tensor(degree_full,device=device),
        ),
        "top20":(
            torch.as_tensor(src_top20,device=device),
            torch.as_tensor(dst_top20,device=device),
            torch.as_tensor(degree_top20,device=device),
        ),
    }
    bias={
        "fit":torch.as_tensor(fit_bias_np,device=device),
        "tune":torch.as_tensor(tune_bias_np,device=device),
        "hold":torch.as_tensor(hold_bias_np,device=device),
    }
    coeff_fit=torch.as_tensor(coeff_fit_np,device=device)
    values_fit=torch.as_tensor(values_fit_np,device=device)
    tune_shift=torch.as_tensor(tune_shift_np,device=device)
    hold_shift=torch.as_tensor(hold_shift_np,device=device)
    tune_truth=torch.as_tensor(tune_truth_np,device=device)
    hold_truth=torch.as_tensor(hold_truth_np,device=device)

    utility=centered_l2(coeff_fit)@centered_l2(coeff_fit).T
    utility.fill_diagonal_(-1e9)
    top=torch.topk(utility,k=min(1600,len(coeff_fit)-1),dim=1)
    target=torch.zeros_like(utility)
    target.scatter_(1,top.indices,F.softmax(top.values/.043,dim=1))
    target=target.detach()

    regimes=[
        ("adaptive_current",True,.055,.05,.40,.70),
        ("adaptive_moderate",True,.055,.04,.30,.70),
        ("fixed_035",False,.035,.05,.40,.70),
        ("fixed_040",False,.040,.05,.40,.70),
        ("fixed_055",False,.055,.05,.40,.70),
    ]
    topks=(200,300,400,600,800,960,1200,1600)

    arms=[
        {"name":"legacy_grouped_ridge","kind":"legacy","graph":None,"bias":False,"lr":2e-4},
        {"name":"fusion_mlp_lr5e5","kind":"learned","graph":None,"bias":False,"lr":5e-5},
        {"name":"fusion_mlp_lr1e4","kind":"learned","graph":None,"bias":False,"lr":1e-4},
        {"name":"fusion_mlp_lr2e4","kind":"learned","graph":None,"bias":False,"lr":2e-4},
        {"name":"fusion_mlp_soft_bias","kind":"learned","graph":None,"bias":True,"lr":1e-4},
        {"name":"fusion_mlp_ppi_full","kind":"learned","graph":"full","bias":False,"lr":1e-4},
        {"name":"fusion_mlp_ppi_top20","kind":"learned","graph":"top20","bias":False,"lr":1e-4},
        {"name":"fusion_mlp_ppi_top20_soft_bias","kind":"learned","graph":"top20","bias":True,"lr":1e-4},
    ]

    def embeddings(model,arm,split):
        if arm["kind"]=="legacy":
            return model.embeddings(legacy[split])
        return model.embeddings(views_all,rows[split])

    def compat(model,arm,q,k,split):
        c=q@k.T
        if arm["bias"]:
            c=c+torch.einsum("qks,s->qk",bias[split],model.beta)
        return c

    results=[]
    states={}
    for ai,arm in enumerate(arms):
        configure_reproducible_torch(SEED+ai,device,fast_cuda=True)
        if arm["kind"]=="legacy":
            model=LegacyRetriever().to(device)
        else:
            topo=topologies[arm["graph"]] if arm["graph"] is not None else topologies["full"]
            model=LearnedIdentityRetriever(widths,graph=arm["graph"] is not None,bias=arm["bias"],
                                           edge_src=topo[0],edge_dst=topo[1],degree=topo[2]).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=arm["lr"],weight_decay=1e-3,fused=True)
        cps={};history=[]
        for epoch in range(1,args.epochs+1):
            model.train()
            k=embeddings(model,arm,"fit");q=k
            c=compat(model,arm,q,k,"fit")
            idx=torch.arange(len(k),device=device);c[idx,idx]=-1e9
            logits=c/.041
            loss=F.kl_div(F.log_softmax(logits,dim=1),target,reduction="batchmean")
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step()
            if epoch==1 or epoch%5==0:
                cps[epoch]={n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
                history.append({"epoch":epoch,"loss":float(loss.detach().cpu())})

        tune_rows=[]
        for epoch,state in cps.items():
            model.load_state_dict(state);model.eval()
            with torch.no_grad():
                k=embeddings(model,arm,"fit");q=embeddings(model,arm,"tune")
                c=compat(model,arm,q,k,"tune")
                for topk in topks:
                    for name,adaptive,temp,tmin,tmax,theta in regimes:
                        W=retrieve(c,topk=topk,adaptive=adaptive,temp=temp,tmin=tmin,tmax=tmax,theta=theta)
                        pred=W@values_fit+tune_shift
                        score=float(rowcorr_torch(pred,tune_truth).mean().cpu())
                        tune_rows.append({"epoch":epoch,"topk":topk,"regime":name,"adaptive":adaptive,
                                          "temperature":temp,"tau_min":tmin,"tau_max":tmax,"theta":theta,"tune_pd":score})
        tune_rows.sort(key=lambda x:x["tune_pd"],reverse=True)
        best=tune_rows[0]
        states[arm["name"]]=cps[best["epoch"]]
        extra={}
        if arm["kind"]=="learned" and arm["bias"]:
            extra["beta"]=model.beta.detach().cpu().numpy().tolist()
        row={"arm":arm,"best":best,"history":history,"top10":tune_rows[:10],**extra}
        results.append(row)
        print("BIO_ID_ARM",json.dumps({"arm":arm,"best":best,**extra},sort_keys=True),flush=True)
        del model,opt
        torch.cuda.empty_cache()

    results.sort(key=lambda x:x["best"]["tune_pd"],reverse=True)
    winner=results[0]
    arm=winner["arm"]
    configure_reproducible_torch(SEED,device,fast_cuda=True)
    if arm["kind"]=="legacy":
        model=LegacyRetriever().to(device)
    else:
        topo=topologies[arm["graph"]] if arm["graph"] is not None else topologies["full"]
        model=LearnedIdentityRetriever(widths,graph=arm["graph"] is not None,bias=arm["bias"],
                                       edge_src=topo[0],edge_dst=topo[1],degree=topo[2]).to(device)
    model.load_state_dict(states[arm["name"]]);model.eval()
    best=winner["best"]
    reg=next(x for x in regimes if x[0]==best["regime"])
    _,adaptive,temp,tmin,tmax,theta=reg
    with torch.no_grad():
        k=embeddings(model,arm,"fit");q=embeddings(model,arm,"hold")
        c=compat(model,arm,q,k,"hold")
        W=retrieve(c,topk=best["topk"],adaptive=adaptive,temp=temp,tmin=tmin,tmax=tmax,theta=theta)
        hold_pred=W@values_fit+hold_shift
        hold_pd=float(rowcorr_torch(hold_pred,hold_truth).mean().cpu())

    # Three-seed TUNE stability for the winner vs the legacy comparator, using the selected architecture
    # but allowing each seed to select its own checkpoint/inference regime.
    stability=[]
    for arm_name in dict.fromkeys(("legacy_grouped_ridge",arm["name"])):
        arm_cfg=next(a for a in arms if a["name"]==arm_name)
        seed_scores=[]
        for seed in (123457,123458,123459):
            configure_reproducible_torch(seed,device,fast_cuda=True)
            if arm_cfg["kind"]=="legacy":
                m=LegacyRetriever().to(device)
            else:
                topo=topologies[arm_cfg["graph"]] if arm_cfg["graph"] is not None else topologies["full"]
                m=LearnedIdentityRetriever(widths,graph=arm_cfg["graph"] is not None,bias=arm_cfg["bias"],
                                           edge_src=topo[0],edge_dst=topo[1],degree=topo[2]).to(device)
            opt=torch.optim.AdamW(m.parameters(),lr=arm_cfg["lr"],weight_decay=1e-3,fused=True)
            cps={}
            for epoch in range(1,args.epochs+1):
                m.train();k=embeddings(m,arm_cfg,"fit");q=k;c=compat(m,arm_cfg,q,k,"fit")
                ii=torch.arange(len(k),device=device);c[ii,ii]=-1e9
                loss=F.kl_div(F.log_softmax(c/.041,dim=1),target,reduction="batchmean")
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.0);opt.step()
                if epoch==1 or epoch%5==0:cps[epoch]={n:t.detach().cpu().clone() for n,t in m.state_dict().items()}
            best_seed=-1e9;best_row=None
            for epoch,state in cps.items():
                m.load_state_dict(state);m.eval()
                with torch.no_grad():
                    k=embeddings(m,arm_cfg,"fit");q=embeddings(m,arm_cfg,"tune");cc=compat(m,arm_cfg,q,k,"tune")
                    for topk in topks:
                        for name,adaptive,temp,tmin,tmax,theta in regimes:
                            WW=retrieve(cc,topk=topk,adaptive=adaptive,temp=temp,tmin=tmin,tmax=tmax,theta=theta)
                            score=float(rowcorr_torch(WW@values_fit+tune_shift,tune_truth).mean().cpu())
                            if score>best_seed:
                                best_seed=score;best_row={"seed":seed,"epoch":epoch,"topk":topk,"regime":name,"tune_pd":score}
            seed_scores.append(best_row)
            del m,opt;torch.cuda.empty_cache()
        stability.append({"arm":arm_name,"rows":seed_scores,
                          "mean_tune":float(np.mean([x["tune_pd"] for x in seed_scores])),
                          "std_tune":float(np.std([x["tune_pd"] for x in seed_scores]))})

    summary={
        "results":results,
        "winner":winner,
        "hold_pd":hold_pd,
        "stability":stability,
        "ppi_edge_artifact":str(edges_path),
        "ppi_full_directed_edge_count":int(len(src_full)),
        "ppi_full_mean_degree":float(degree_full.mean()),
        "ppi_top20_directed_edge_count":int(len(src_top20)),
        "ppi_top20_mean_degree":float(degree_top20.mean()),
        "shift_penalty":shift_penalty,
        "raw_symmetric_reference_hold":0.5728126425146555,
        "frozen_corrected_reference_hold":0.5742265340441273,
        "note":"Corrected end-to-end identity experiment. Legacy uses the exact accepted standardized/scaled Family64 block. Learned arms use per-prior MLPs and Fusion MLP with dropout. Soft bias is zero-initialized and bounded. PPI GraphSAGE compares full union against top-20 support-pruned topology. HOLD read only for the TUNE-selected arm.",
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("BIO_ID_FINAL",json.dumps(summary,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
