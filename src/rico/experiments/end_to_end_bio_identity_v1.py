"""End-to-end biological identity experiment: fusion MLP vs soft PPI bias vs one-hop PPI GraphSAGE."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from rico.config import ResponseTargetBundleConfig
from rico.domain.cluster64 import load_cluster64_hopfield_arrays
from rico.domain.graph_svd_impute import frozen_descriptor_blocks
from rico.domain.hopfield import HopfieldEncoder, configure_reproducible_torch
from rico.domain.response_targets import _ridge_predict, _row_correlation_mean
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build

SOURCES=("gene_family","ppi_spectral","grn_ppr_src","corum")
BASE_SEED=123457


def rowcorr_np(a:np.ndarray,b:np.ndarray)->float:
    aa=a-a.mean(1,keepdims=True);bb=b-b.mean(1,keepdims=True)
    den=np.maximum(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1),1e-8)
    return float(np.mean(np.sum(aa*bb,axis=1)/den))


def centered_l2(x:torch.Tensor)->torch.Tensor:
    y=x-x.mean(1,keepdim=True)
    return F.normalize(y,dim=1)


def load_ppi_edges(prod:Path,n_nodes:int)->tuple[np.ndarray,Path]:
    candidates=sorted(
        Path(p) for p in glob.glob(
            str(prod/"experiments/interaction_family/runs/canonical/*/artifacts/build_ppi_union/edges/interactions/ppi_union/edges.npz")
        )
    )
    if not candidates:
        raise FileNotFoundError("no PPI edge artifact found")
    path=candidates[-1]
    with np.load(path,allow_pickle=False) as z:
        a=np.asarray(z["row_a"],dtype=np.int64)
        b=np.asarray(z["row_b"],dtype=np.int64)
    good=(a>=0)&(b>=0)&(a!=b)&(a<n_nodes)&(b<n_nodes)
    a=a[good];b=b[good]
    adj=np.zeros((n_nodes,n_nodes),dtype=np.float32)
    adj[a,b]=1.0;adj[b,a]=1.0
    np.fill_diagonal(adj,0.0)
    return adj,path


class SourceEncoder(nn.Module):
    def __init__(self,width:int):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(width,64),nn.GELU(),nn.LayerNorm(64),
            nn.Linear(64,32),nn.GELU(),
        )
    def forward(self,x): return self.net(x)


class BiologicalFusion(nn.Module):
    def __init__(self,widths:dict[str,int]):
        super().__init__()
        self.encoders=nn.ModuleDict({s:SourceEncoder(widths[s]) for s in SOURCES})
        self.fuse=nn.Sequential(
            nn.Linear(128,128),nn.GELU(),nn.LayerNorm(128),
            nn.Linear(128,64),nn.LayerNorm(64),
        )
    def forward(self,views:dict[str,torch.Tensor])->torch.Tensor:
        return self.fuse(torch.cat([self.encoders[s](views[s]) for s in SOURCES],dim=1))


class FusionRetriever(nn.Module):
    def __init__(self,widths:dict[str,int],graph:bool=False):
        super().__init__()
        self.bio=BiologicalFusion(widths)
        self.graph=graph
        if graph:
            self.graph_update=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.LayerNorm(64))
        self.adapter=HopfieldEncoder(64,384,128)

    def identities(self,all_views:dict[str,torch.Tensor],adj_norm:torch.Tensor|None)->torch.Tensor:
        z=self.bio(all_views)
        if self.graph:
            if adj_norm is None:
                raise ValueError("graph variant requires adjacency")
            neigh=torch.sparse.mm(adj_norm,z)
            z=self.graph_update(torch.cat([z,neigh],dim=1))
        return z

    def embed_rows(self,z_all:torch.Tensor,rows:torch.Tensor)->torch.Tensor:
        return self.adapter(z_all[rows])


class FixedFamilyRetriever(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=HopfieldEncoder(64,384,128)
    def embed(self,x:torch.Tensor)->torch.Tensor:
        return self.adapter(x)


def make_sparse_norm(adj:np.ndarray,device:torch.device)->torch.Tensor:
    deg=np.maximum(adj.sum(1),1.0)
    rows,cols=np.nonzero(adj)
    vals=(1.0/deg[rows]).astype(np.float32)
    idx=torch.as_tensor(np.stack([rows,cols]),device=device,dtype=torch.long)
    val=torch.as_tensor(vals,device=device)
    return torch.sparse_coo_tensor(idx,val,size=adj.shape,device=device).coalesce()


def inference_weights(query,keys,bias,*,topk:int,regime:str):
    sim=query@keys.T
    if bias is not None:
        sim=sim+bias
    sel=torch.topk(sim,k=min(topk,sim.shape[1]),dim=1)
    if regime=="adaptive_current":
        mx=sel.values.max(1,keepdim=True).values
        tau=.05+.35*torch.sigmoid(25.0*(.70-mx))
    elif regime=="adaptive_moderate":
        mx=sel.values.max(1,keepdim=True).values
        tau=.04+.26*torch.sigmoid(25.0*(.70-mx))
    elif regime=="fixed035":
        tau=torch.full((sel.values.shape[0],1),.035,device=sim.device)
    elif regime=="fixed040":
        tau=torch.full((sel.values.shape[0],1),.040,device=sim.device)
    elif regime=="fixed055":
        tau=torch.full((sel.values.shape[0],1),.055,device=sim.device)
    else:
        raise ValueError(regime)
    w=F.softmax(sel.values/tau,dim=1)
    dense=torch.zeros_like(sim);dense.scatter_(1,sel.indices,w)
    return dense


def main()->None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=90)
    parser.add_argument("--exp-root",type=Path,default=Path("/home/machina/rico-controlstate-stopping-experiment"))
    parser.add_argument("--prod-root",type=Path,default=Path("/home/machina/rico"))
    args=parser.parse_args()

    EXP=args.exp_root;PROD=args.prod_root
    ROOT=EXP/"family64_compact_retune"/"r1e5_p0125"
    OUT=EXP/"end_to_end_bio_identity_v1";OUT.mkdir(parents=True,exist_ok=True)

    final_desc=ROOT/"cluster64_gnn.npz"
    targets=ROOT/"response_target_bundle.npz"
    meta=ROOT/"response_target_bundle.json"
    ctrl=ROOT/"ctrl19_holdout.npz"
    family_path=ROOT/"family64.npz"
    scoring=EXP/"strict_fit_only_1500"/"global_control_scoring_truth.npz"
    catalog_path=PROD/"inputs/regenerated/gene_catalog.json"
    graph_dir=Path("/home/machina/rico-fullstack-controlstate-ablation/correct_0580_shared")
    prior_paths={
        "gene_family":PROD/"inputs/regenerated/priors/gene_family.npz",
        "ppi_spectral":PROD/"inputs/regenerated/priors/ppi_spectral.npz",
        "grn_ppr_src":graph_dir/"grn_ppr_src.npz",
        "corum":PROD/"inputs/regenerated/priors/corum.npz",
    }
    for p in (final_desc,targets,meta,ctrl,family_path,scoring,catalog_path,*prior_paths.values()):
        if not p.exists():
            raise FileNotFoundError(p)

    arrays=load_cluster64_hopfield_arrays(
        cluster64_descriptors_path=final_desc,
        response_targets_path=targets,
        response_targets_metadata_path=meta,
    )
    feat_final,_=frozen_descriptor_blocks(final_desc)
    catalog=load_gene_catalog(catalog_path)
    catalog_ids=np.asarray([g.hgnc_id for g in catalog.genes]).astype(str)
    id_to_row={x:i for i,x in enumerate(catalog_ids)}

    priors={s:load_prior_build(prior_paths[s],catalog=catalog) for s in SOURCES}
    raw_all={s:np.asarray(priors[s].matrix,dtype=np.float32) for s in SOURCES}

    with np.load(family_path,allow_pickle=False) as z:
        split_ids={
            "fit":np.asarray(z["hgnc_ids_fit"]).astype(str),
            "tune":np.asarray(z["hgnc_ids_tune"]).astype(str),
            "hold":np.asarray(z["hgnc_ids_hold_proxy"]).astype(str),
        }
    split_rows={s:np.asarray([id_to_row[x] for x in split_ids[s]],dtype=np.int64) for s in split_ids}

    views_all={}
    for s in SOURCES:
        fit_raw=raw_all[s][split_rows["fit"]]
        mean=fit_raw.mean(0,keepdims=True)
        std=np.maximum(fit_raw.std(0,keepdims=True),1e-5)
        views_all[s]=((raw_all[s]-mean)/std).astype(np.float32)

    adj,edge_path=load_ppi_edges(PROD,len(catalog_ids))
    ppi_bias_np={
        split:adj[np.ix_(split_rows[split],split_rows["fit"])].astype(np.float32)
        for split in ("fit","tune","hold")
    }
    np.fill_diagonal(ppi_bias_np["fit"],0.0)

    device=torch.device("cuda")
    adj_norm=make_sparse_norm(adj,device)
    views={s:torch.as_tensor(views_all[s],device=device) for s in SOURCES}
    rows_t={s:torch.as_tensor(split_rows[s],device=device) for s in split_rows}
    ppi_bias={s:torch.as_tensor(ppi_bias_np[s],device=device) for s in ppi_bias_np}

    coeff_fit=torch.as_tensor(np.asarray(arrays.coefficient["fit"],dtype=np.float32),device=device)
    values_fit=torch.as_tensor(np.asarray(arrays.matched_delta["fit"],dtype=np.float32),device=device)
    fixed_family={
        "fit":torch.as_tensor(np.asarray(feat_final["fit"][:,128:192],dtype=np.float32),device=device),
        "tune":torch.as_tensor(np.asarray(feat_final["tune"][:,128:192],dtype=np.float32),device=device),
        "hold":torch.as_tensor(np.asarray(feat_final["hold"][:,128:192],dtype=np.float32),device=device),
    }

    with np.load(ctrl,allow_pickle=False) as z:
        ctrl_fit=np.asarray(z["ctrl19_fit"],dtype=np.float32)
        decoder=np.asarray(z["cluster_decoder"],dtype=np.float32)
        pt=np.asarray(z["cluster_probability_tune"],dtype=np.float32)
        ph=np.asarray(z["cluster_probability_hold"],dtype=np.float32)
    pred_ctrl_tune=(pt@decoder).astype(np.float32)
    pred_ctrl_hold=(ph@decoder).astype(np.float32)
    fit_shift=np.asarray(arrays.gene_shift["fit"],dtype=np.float32)
    tune_shift_truth=np.asarray(arrays.gene_shift["tune"],dtype=np.float32)
    penalties=[]
    for lam in ResponseTargetBundleConfig().ridge_penalties:
        p=_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_tune,float(lam))
        penalties.append((float(lam),_row_correlation_mean(p,tune_shift_truth)))
    shift_penalty=max(penalties,key=lambda x:x[1])[0]
    tune_shift=torch.as_tensor(_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_tune,shift_penalty),device=device)
    hold_shift=torch.as_tensor(_ridge_predict(ctrl_fit,fit_shift,pred_ctrl_hold,shift_penalty),device=device)

    with np.load(scoring,allow_pickle=False) as z:
        tune_truth_np=np.asarray(z["global_delta_tune"],dtype=np.float32)
        hold_truth_np=np.asarray(z["global_delta_hold"],dtype=np.float32)
    tune_truth=torch.as_tensor(tune_truth_np,device=device)
    hold_truth=torch.as_tensor(hold_truth_np,device=device)

    utility=centered_l2(coeff_fit)@centered_l2(coeff_fit).T
    utility.fill_diagonal_(-1e9)
    top=torch.topk(utility,k=min(1600,len(coeff_fit)-1),dim=1)
    target=torch.zeros_like(utility)
    target.scatter_(1,top.indices,F.softmax(top.values/.043,dim=1))
    target=target.detach()

    widths={s:views_all[s].shape[1] for s in SOURCES}
    regimes=("adaptive_current","adaptive_moderate","fixed035","fixed040","fixed055")
    topks=(400,800,960,1200,1600)

    configs=[
        {"name":"grouped_ridge_identity","kind":"fixed","lambda":0.0},
        {"name":"fusion_mlp","kind":"fusion","lambda":0.0},
        {"name":"ppi_graphsage","kind":"graph","lambda":0.0},
    ]
    for lam in (.0025,.005,.01,.02,.04,.08):
        configs.append({"name":f"fusion_mlp_ppi_bias_{lam:g}","kind":"fusion","lambda":lam})

    def train_one(cfg,seed):
        configure_reproducible_torch(seed,device,fast_cuda=True)
        model=FixedFamilyRetriever().to(device) if cfg["kind"]=="fixed" else FusionRetriever(widths,graph=(cfg["kind"]=="graph")).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-3,fused=True)
        cps={};history=[]
        for epoch in range(1,args.epochs+1):
            model.train()
            if cfg["kind"]=="fixed":
                fit_emb=model.embed(fixed_family["fit"])
            else:
                z=model.identities(views,adj_norm if cfg["kind"]=="graph" else None)
                fit_emb=model.embed_rows(z,rows_t["fit"])
            sim=fit_emb@fit_emb.T
            if float(cfg["lambda"])>0:
                sim=sim+float(cfg["lambda"])*ppi_bias["fit"]
            sim.fill_diagonal_(-1e9)
            loss=F.kl_div(F.log_softmax(sim/.041,dim=1),target,reduction="batchmean")
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.0);opt.step()
            if epoch==1 or epoch%10==0:
                cps[epoch]={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
                history.append({"epoch":epoch,"loss":float(loss.detach().cpu())})
        return model,cps,history

    def tune_search(model,cps,cfg):
        rows=[]
        for epoch,state in cps.items():
            model.load_state_dict(state);model.eval()
            with torch.no_grad():
                if cfg["kind"]=="fixed":
                    k=model.embed(fixed_family["fit"]);q=model.embed(fixed_family["tune"])
                else:
                    z=model.identities(views,adj_norm if cfg["kind"]=="graph" else None)
                    k=model.embed_rows(z,rows_t["fit"]);q=model.embed_rows(z,rows_t["tune"])
                bias=float(cfg["lambda"])*ppi_bias["tune"] if float(cfg["lambda"])>0 else None
                for topk in topks:
                    for regime in regimes:
                        W=inference_weights(q,k,bias,topk=topk,regime=regime)
                        pred=W@values_fit+tune_shift
                        score=rowcorr_np(pred.cpu().numpy(),tune_truth_np)
                        coeff_pred=W@coeff_fit
                        coeff_corr=rowcorr_np(coeff_pred.cpu().numpy(),np.asarray(arrays.coefficient["tune"],dtype=np.float32))
                        rows.append({"epoch":epoch,"topk":topk,"regime":regime,"tune_pd":score,"tune_coeff_corr":coeff_corr})
        rows.sort(key=lambda x:x["tune_pd"],reverse=True)
        return rows[0],cps[rows[0]["epoch"]],rows[:12]

    phase1=[]
    for i,cfg in enumerate(configs):
        model,cps,hist=train_one(cfg,BASE_SEED)
        best,state,top12=tune_search(model,cps,cfg)
        phase1.append({"cfg":cfg,"best":best,"top12":top12,"history":hist})
        print("BIO_ID_V1_PHASE1",json.dumps({"i":i,"n":len(configs),"cfg":cfg,"best":best},sort_keys=True),flush=True)
        del model,cps;torch.cuda.empty_cache()
    phase1.sort(key=lambda x:x["best"]["tune_pd"],reverse=True)

    representatives=[]
    for kind in ("fixed","fusion","graph"):
        rows=[x for x in phase1 if x["cfg"]["kind"]==kind]
        if rows: representatives.append(rows[0])
    bias_rows=[x for x in phase1 if float(x["cfg"]["lambda"])>0]
    if bias_rows and all(x["cfg"]["name"]!=bias_rows[0]["cfg"]["name"] for x in representatives):
        representatives.append(bias_rows[0])

    stability=[]
    for parent in representatives:
        cfg=parent["cfg"];seed_rows=[]
        for seed in (123457,123458,123459):
            model,cps,hist=train_one(cfg,seed)
            best,state,top12=tune_search(model,cps,cfg)
            seed_rows.append({"seed":seed,"best":best})
            del model,cps;torch.cuda.empty_cache()
        stability.append({
            "cfg":cfg,
            "mean_tune_pd":float(np.mean([x["best"]["tune_pd"] for x in seed_rows])),
            "std_tune_pd":float(np.std([x["best"]["tune_pd"] for x in seed_rows])),
            "seeds":seed_rows,
        })
    stability.sort(key=lambda x:x["mean_tune_pd"],reverse=True)
    winner=stability[0]

    model,cps,hist=train_one(winner["cfg"],BASE_SEED)
    best,state,top12=tune_search(model,cps,winner["cfg"])
    model.load_state_dict(state);model.eval()
    with torch.no_grad():
        if winner["cfg"]["kind"]=="fixed":
            k=model.embed(fixed_family["fit"]);q=model.embed(fixed_family["hold"])
        else:
            z=model.identities(views,adj_norm if winner["cfg"]["kind"]=="graph" else None)
            k=model.embed_rows(z,rows_t["fit"]);q=model.embed_rows(z,rows_t["hold"])
        bias=float(winner["cfg"]["lambda"])*ppi_bias["hold"] if float(winner["cfg"]["lambda"])>0 else None
        W=inference_weights(q,k,bias,topk=best["topk"],regime=best["regime"])
        hold_pred=W@values_fit+hold_shift
        hold_pd=rowcorr_np(hold_pred.cpu().numpy(),hold_truth_np)

    def state_sha(st):
        h=hashlib.sha256()
        for n in sorted(st):
            h.update(n.encode());h.update(st[n].numpy().tobytes())
        return h.hexdigest()

    frozen={
        "ppi_edge_artifact":str(edge_path),
        "prior_sources":list(SOURCES),
        "winner":winner,
        "canonical_best":best,
        "state_sha256":state_sha(state),
        "shift_penalty":shift_penalty,
        "selection":"TUNE-only config/family selection, 3-seed mean; HOLD read once after freeze",
    }
    (OUT/"frozen_config.json").write_text(json.dumps(frozen,indent=2,sort_keys=True)+"\\n")
    torch.save({"state_dict":state,"config":frozen},OUT/"winner.pt")

    summary={
        "phase1":phase1,
        "stability":stability,
        "winner":winner,
        "canonical_best":best,
        "hold_pd":hold_pd,
        "raw_symmetric_reference_hold":0.5728126425146555,
        "frozen_corrected_reference_hold":0.5742265340441273,
        "focused_asymmetric_reference_hold":0.5707935094833374,
        "ppi_edge_artifact":str(edge_path),
        "ppi_edge_count_undirected":int(adj.sum()/2),
        "shift_penalty":shift_penalty,
    }
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\\n")
    print("BIO_ID_V1_FINAL",json.dumps({
        "winner":winner,
        "canonical_best":best,
        "hold_pd":hold_pd,
        "ppi_edge_count_undirected":int(adj.sum()/2),
    },sort_keys=True),flush=True)


if __name__=="__main__":
    main()
