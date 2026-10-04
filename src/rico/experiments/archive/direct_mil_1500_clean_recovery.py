"""Direct-MIL recovery on the 1500-step control state and cleaned Family64.

This is a deliberately matched recovery panel.  The upstream stack is frozen:
- exact 1500-step control state;
- numerically cleaned/stabilized four-source Family64
  (gene_family, ppi_spectral, grn_ppr_src, corum);
- ctrl19 rebuilt from that Family64 and the 1500 state;
- current FIT-only direct response target base;
- cell-level matched residuals regenerated from the 1500 state;
- historical 4-head self-attention MIL teacher topology.

The panel then tests the historical Direct-MIL ingredients that were absent from
the recent clean ~0.57 runs: 176-D student input, family-biased donor scoring,
ridge-whiten + teacher-neighbor donor memory, and a legal FIT-only Step03.

All fitting uses FIT.  TUNE selects checkpoints, scorer settings, and Step03.
HOLD truth is first read only after the complete TUNE ranking is persisted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.config import ResponseTargetBundleConfig
from rico.domain.ctrl19_holdout import (
    Ctrl19HoldoutConfig,
    build_ctrl19_holdout,
    write_ctrl19_holdout,
)
from rico.domain.archive.direct_mil import DirectMILStudent, ridge_whiten_teacher_smooth
from rico.domain.response_targets import (
    build_response_target_bundle,
    write_response_target_bundle,
)
from rico.eval.metrics import pearson_delta
from rico.experiments.archive.clean_mil_behavior_distill import _load_data
from rico.experiments.archive.clean_mil_frozen_teacher import PrivilegedTeacher
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import (
    Family64Config,
    load_prior_build,
    _grouped_ridge_predictions,
    _direct_svd64_coefficient_targets,
)

EXP = Path("/home/machina/rico-controlstate-stopping-experiment")
PROD = Path("/home/machina/rico")
SOURCE_FAMILY_ROOT = EXP / "family64_compact_retune" / "r1e5_p0125"
GRN_RECOVERY_ROOT = EXP / "grn_recovery_comparison" / "36109862564"
BASE_ROOT = EXP / "strict_fit_only_1500"
STATE_ROOT = EXP / "states" / "1500"
DEFAULT_OUT = EXP / "direct_mil_1500_clean_recovery"

SEED = 123_460
HIDDEN = 256
LATENT = 128
BATCH = 128
MAX_CELLS = 192
TEACHER_EPOCHS = 40
TEACHER_EVAL_EVERY = 5
STUDENT_EPOCHS = 64
STUDENT_EVAL_EVERY = 4
LR = 1.0e-3
WD = 1.0e-4
GRAD_CLIP = 5.0

INFER_TEMPS = (0.06, 0.08, 0.10, 0.12, 0.16)
INFER_FAMILY = (0.0, 4.0, 8.0, 12.0, 16.0)
INFER_SUPPORT = (0, 1024, 1280)
STEP03_ALPHAS = (100.0, 500.0, 1000.0, 1400.0, 2000.0, 5000.0)
STEP03_SHRINKS = (0.35, 0.50, 0.58, 0.70, 1.00)
SLOPE_RIDGE = 10.0
SLOPE_CLIP = (0.25, 4.0)


@dataclass(frozen=True)
class StudentArm:
    name: str
    width: Literal[64, 176]
    train_family_weight: float
    train_temperature: float
    memory: Literal["raw", "historical"]


ARMS: tuple[StudentArm, ...] = (
    StudentArm("f64_tf0_t006_raw", 64, 0.0, 0.06, "raw"),
    StudentArm("f64_tf12_t006_hist", 64, 12.0, 0.06, "historical"),
    StudentArm("f64_tf12_t010_hist", 64, 12.0, 0.10, "historical"),
    StudentArm("f64_tf0_t010_hist", 64, 0.0, 0.10, "historical"),
    StudentArm("f176_tf0_t006_raw", 176, 0.0, 0.06, "raw"),
    StudentArm("f176_tf12_t006_hist", 176, 12.0, 0.06, "historical"),
    StudentArm("f176_tf12_t010_hist", 176, 12.0, 0.10, "historical"),
    StudentArm("f176_tf0_t010_hist", 176, 0.0, 0.10, "historical"),
)


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def rowcorr_t(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred - pred.mean(1, keepdim=True)
    y = target - target.mean(1, keepdim=True)
    return (p * y).sum(1) / (p.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-8)


def rowcorr_np(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, np.float64)
    y = np.asarray(target, np.float64)
    p -= p.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    d = np.maximum(np.linalg.norm(p, axis=1) * np.linalg.norm(y, axis=1), 1e-12)
    return float(np.mean(np.sum(p * y, axis=1) / d))


def fit_standardize(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    ref = np.asarray(arrays[0], np.float32)
    mean = ref.mean(0, keepdims=True)
    std = np.maximum(ref.std(0, keepdims=True), 1e-6)
    return tuple(np.nan_to_num((np.asarray(a, np.float32) - mean) / std).astype(np.float32) for a in arrays)


def _family_axes() -> dict[str, np.ndarray]:
    path = SOURCE_FAMILY_ROOT / "family64.npz"
    with np.load(path, allow_pickle=False) as z:
        return {
            "perts_fit": z["perts_fit"].astype(str),
            "perts_tune": z["perts_tune"].astype(str),
            "perts_hold": z["perts_hold_proxy"].astype(str),
            "hgnc_fit": z["hgnc_ids_fit"].astype(str),
            "hgnc_tune": z["hgnc_ids_tune"].astype(str),
            "hgnc_hold": z["hgnc_ids_hold_proxy"].astype(str),
        }


def _clean_standardize(support: np.ndarray, query: np.ndarray, widths: dict[str,int]) -> tuple[np.ndarray,np.ndarray]:
    """FIT-only per-source scaling with the qualified 1% block-RMS floor."""
    mean=support.mean(0,keepdims=True); std=support.std(0,keepdims=True); scale=std.copy()
    cursor=0
    for name,width in widths.items():
        local=std[0,cursor:cursor+width]
        rms=float(np.sqrt(np.mean(local.astype(np.float64)**2)))
        floor=1.0 if rms==0 else max(1e-6,0.01*rms)
        scale[0,cursor:cursor+width]=np.maximum(local,floor)
        cursor+=width
    def z(x):
        a=((x-mean)/scale).astype(np.float32)
        return np.concatenate((a,np.ones((len(a),1),np.float32)),1)
    return z(support),z(query)


def build_clean_family64(out: Path) -> Path:
    """Rebuild Family64 from pinned corrected PPI + repaired GRN bytes."""
    axes=_family_axes()
    ppi_path=out/"sources"/"ppi_spectral.npz"
    grn_path=GRN_RECOVERY_ROOT/"features"/"ppi_joung_src.npz"
    gene_path=PROD/"inputs/regenerated/priors/gene_family.npz"
    corum_path=PROD/"inputs/regenerated/priors/corum.npz"
    for p in (ppi_path,grn_path,gene_path,corum_path):
        if not p.exists(): raise FileNotFoundError(p)

    catalog=load_gene_catalog(PROD/"inputs/regenerated/gene_catalog.json")
    blocks={
        "gene_family":load_prior_build(gene_path,catalog=catalog),
        "ppi_spectral":load_prior_build(ppi_path,catalog=catalog),
        "grn_ppr_src":load_prior_build(grn_path,catalog=catalog),
        "corum":load_prior_build(corum_path,catalog=catalog),
    }
    expected=tuple(g.hgnc_id for g in catalog.genes)
    for name,b in blocks.items():
        if tuple(b.hgnc_ids)!=expected: raise ValueError(f"{name} axis mismatch")
    row={g.hgnc_id:i for i,g in enumerate(catalog.genes)}
    ids_all=np.concatenate((axes["hgnc_fit"],axes["hgnc_tune"],axes["hgnc_hold"]))
    rows_all=np.asarray([row[x] for x in ids_all],np.int64)
    parts=[]; widths={}
    for name in ("gene_family","ppi_spectral","grn_ppr_src","corum"):
        a=np.asarray(blocks[name].matrix,np.float32)
        parts.append(a[rows_all]); widths[name]=a.shape[1]
    raw=np.concatenate(parts,1)
    nf,nt,nh=len(axes["hgnc_fit"]),len(axes["hgnc_tune"]),len(axes["hgnc_hold"])
    raw_fit=raw[:nf]; raw_query=raw[nf:]
    aug_fit,aug_query=_clean_standardize(raw_fit,raw_query,widths)

    with np.load(BASE_ROOT/"response_target_base.npz",allow_pickle=False) as z:
        coeff_fit=np.asarray(z["coefficient_targets_fit"],np.float32)
        np.testing.assert_array_equal(z["perts_fit"].astype(str),axes["perts_fit"])
    target64=_direct_svd64_coefficient_targets(
        {"fit":coeff_fit},64,whiten=True,refit_scope="fit_only"
    )["fit"]
    config=Family64Config(
        source_names=("gene_family","ppi_spectral","grn_ppr_src","corum"),
        penalties={"gene_family":1.0,"ppi_spectral":0.125,"grn_ppr_src":1.0,"corum":1.0},
        ridge_scale=100000.0,
        dimensions=64,
        target_mode="direct_whiten_svd64",
        refit_scope="fit_only",
        compute_device="cuda",
    )
    pred=_grouped_ridge_predictions(
        {"fit":aug_fit,"query":aug_query},{"fit":target64},widths,config
    )
    fit_raw=np.asarray(pred["fit"],np.float32)
    query_raw=np.asarray(pred["query"],np.float32)
    mean=fit_raw.mean(0,keepdims=True); scale=np.maximum(fit_raw.std(0,keepdims=True),1e-6)
    fit=(1.4*(fit_raw-mean)/scale).astype(np.float32)
    query=(1.4*(query_raw-mean)/scale).astype(np.float32)
    tune=query[:nt]; hold=query[nt:nt+nh]
    for a in (fit,tune,hold):
        if a.shape[1]!=64 or not np.isfinite(a).all(): raise ValueError("bad clean Family64")

    path=out/"stack"/"family64.npz"; path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
        path,
        family64_fit=fit,family64_tune=tune,family64_hold_proxy=hold,
        perts_fit=axes["perts_fit"],perts_tune=axes["perts_tune"],perts_hold_proxy=axes["perts_hold"],
        hgnc_ids_fit=axes["hgnc_fit"],hgnc_ids_tune=axes["hgnc_tune"],hgnc_ids_hold_proxy=axes["hgnc_hold"],
    )
    write_json(out/"family64_source_contract.json",{
        "source_names":["gene_family","ppi_spectral","grn_ppr_src","corum"],
        "ppi_source":str(ppi_path),"ppi_sha256":sha(ppi_path),
        "grn_source":str(grn_path),"grn_sha256":sha(grn_path),
        "grn_source_run":36109862564,"grn_arm":"ppi_joung",
        "ridge_scale":100000.0,"ppi_penalty":0.125,
        "source_scaling":"FIT-only 1% block-RMS std floor; absolute 1e-6",
        "output_scale":1.4,
    })
    return path


def build_stack(out: Path) -> tuple[Path, dict[str, Any]]:
    family = build_clean_family64(out)
    splits = PROD / ".viper/workspaces/01M2VMC3EJJR13BQ5588WJY86C/attempt-1/inputs/build_response_target_base/perturbation_splits/splits/perturbation_splits.json"
    state = STATE_ROOT / "control_state.npz"
    state_meta = STATE_ROOT / "control_state.json"
    for p in (splits, state, state_meta, BASE_ROOT/"response_target_base.npz", BASE_ROOT/"response_target_base.json"):
        if not p.exists():
            raise FileNotFoundError(p)

    ctrl_npz = out / "stack" / "ctrl19_holdout.npz"
    ctrl_json = out / "stack" / "ctrl19_holdout.json"
    ctrl = build_ctrl19_holdout(
        control_state=state,
        perturbation_splits=splits,
        family64=family,
        config=Ctrl19HoldoutConfig(
            refit_scope="fit_only",
            device="cuda",
            clusters=64,
            cluster_whitening=True,
        ),
    )
    write_ctrl19_holdout(ctrl_npz, ctrl_json, ctrl)

    target_npz = out / "stack" / "response_target_bundle.npz"
    target_json = out / "stack" / "response_target_bundle.json"
    target = build_response_target_bundle(
        response_target_base=BASE_ROOT/"response_target_base.npz",
        response_target_base_metadata=BASE_ROOT/"response_target_base.json",
        ctrl19_holdout=ctrl_npz,
        ctrl19_holdout_metadata=ctrl_json,
        config=ResponseTargetBundleConfig(refit_scope="fit_only"),
    )
    write_response_target_bundle(target_npz, target_json, target)
    return out/"stack", {
        "family64_sha256": sha(family),
        "control_state_sha256": sha(state),
        "control_state_metadata_sha256": sha(state_meta),
        "ctrl19_sha256": sha(ctrl_npz),
        "response_bundle_sha256": sha(target_npz),
        "ctrl_selected_epoch": int(ctrl.metadata.selected_epoch),
        "ctrl_selected_tune_kl": float(ctrl.metadata.selected_tune_kl),
        "shift_penalty": float(target.metadata.hold_shift_ridge.selected_penalty),
        "shift_tune_rowcorr": float(target.metadata.hold_shift_ridge.selected_tune_row_correlation),
    }


def ppi112_features(family_path: Path, ppi_union_path: Path) -> dict[str, np.ndarray]:
    """Exact historical 112-D interaction tail from the corrected PPI-union matrix."""
    with np.load(ppi_union_path,allow_pickle=False) as z:
        matrix=np.asarray(z["E"],np.float32)
        graph_ids=z["hgnc_ids"].astype(str)
    row={x:i for i,x in enumerate(graph_ids.tolist())}
    with np.load(family_path,allow_pickle=False) as z:
        ids={"fit":z["hgnc_ids_fit"].astype(str),"tune":z["hgnc_ids_tune"].astype(str),"hold":z["hgnc_ids_hold_proxy"].astype(str)}
    rows={}
    for split,axis in ids.items():
        a=matrix[np.asarray([row[x] for x in axis],np.int64)]
        a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        rows[split]=a.astype(np.float32)
    fit=rows["fit"]; mean=fit.mean(0,keepdims=True); scale=fit.std(0,keepdims=True)
    scale=np.where(scale>1e-6,scale,1.0).astype(np.float32)
    zrows={s:np.nan_to_num((a-mean)/scale).astype(np.float32) for s,a in rows.items()}
    seed_all(0)
    xf=torch.as_tensor(zrows["fit"],dtype=torch.float32,device="cuda")
    q=min(112,xf.shape[0]-1,xf.shape[1])
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    _u,_sv,basis=torch.pca_lowrank(xf,q=q,center=False,niter=2)
    basis=basis[:,:q].clone()
    for col in range(q):
        pivot=int(torch.argmax(torch.abs(basis[:,col])).item())
        if float(basis[pivot,col].item())<0: basis[:,col]=-basis[:,col]
    out={s:(torch.as_tensor(a,dtype=torch.float32,device="cuda")@basis).cpu().numpy().astype(np.float32) for s,a in zrows.items()}
    if out["fit"].shape[1]!=112: raise RuntimeError(out["fit"].shape)
    return out


def teacher_bank(data, device: torch.device) -> tuple[PrivilegedTeacher, np.ndarray, dict[str, Any]]:
    """Train the historical self-attention teacher on 1500-step FIT cell bags."""
    seed_all(SEED)
    model = PrivilegedTeacher(data.identity["fit"].shape[1], LATENT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, fused=True)
    identity = torch.as_tensor(data.identity["fit"], device=device)
    bag = torch.as_tensor(data.bags_fit, device=device)
    mask = torch.as_tensor(data.masks_fit, device=device)
    coeff = torch.as_tensor(data.coeff["fit"], device=device)
    mean = torch.as_tensor(data.coefficient_mean, device=device)
    std = torch.as_tensor(data.coefficient_std, device=device)
    coeff_z = (coeff - mean) / std
    decoder = torch.as_tensor(data.decoder, device=device)
    matched = torch.as_tensor(data.matched_fit, device=device)
    n = identity.shape[0]
    gen = torch.Generator(device=device); gen.manual_seed(SEED+91)
    best = None
    history = []

    for epoch in range(1, TEACHER_EPOCHS+1):
        # Lagged privileged keys make the retrieval geometry an explicit FIT objective.
        model.eval()
        with torch.no_grad():
            chunks=[]
            for st in range(0,n,256):
                en=min(st+256,n)
                k,_=model(identity[st:en],bag[st:en],mask[st:en])
                chunks.append(k)
            lagged=torch.cat(chunks).detach()
        model.train()
        order=torch.randperm(n,generator=gen,device=device)
        running=0.0
        for st in range(0,n,BATCH):
            idx=order[st:st+BATCH]
            key,pred_z=model(identity[idx],bag[idx],mask[idx])
            pred=pred_z*std+mean
            logits=key@lagged.T/0.10
            rows=torch.arange(len(idx),device=device); logits[rows,idx]=-1e9
            w=torch.softmax(logits,1)
            retr=w@coeff
            loss_coeff=F.mse_loss(pred_z,coeff_z[idx])
            loss_gene=F.mse_loss(pred@decoder.T,matched[idx])
            loss_retr=F.mse_loss((retr-mean)/std,coeff_z[idx])
            loss_corr=1.0-rowcorr_t(retr,coeff[idx]).mean()
            loss=loss_coeff+loss_gene+loss_retr+0.20*loss_corr
            if not torch.isfinite(loss): raise RuntimeError("teacher loss nonfinite")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); opt.step()
            running+=float(loss.detach().cpu())
        if epoch==1 or epoch%TEACHER_EVAL_EVERY==0:
            model.eval()
            with torch.no_grad():
                keys=[]
                for st in range(0,n,256):
                    en=min(st+256,n); k,_=model(identity[st:en],bag[st:en],mask[st:en]); keys.append(k)
                keys=torch.cat(keys)
                logits=keys@keys.T/0.10
                logits.fill_diagonal_(-1e9)
                retr=torch.softmax(logits,1)@coeff
                score=float(rowcorr_t(retr,coeff).mean().cpu())
            row={"epoch":epoch,"fit_loo_coeff_rowcorr":score,"loss":running/max(math.ceil(n/BATCH),1)}
            history.append(row)
            print("RECOVERY_TEACHER",json.dumps(row,sort_keys=True),flush=True)
            if best is None or score>best["score"]:
                best={"score":score,"epoch":epoch,"state":copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})}
    assert best is not None
    model.load_state_dict(best["state"]); model.eval()
    with torch.no_grad():
        keys=[]
        for st in range(0,n,256):
            en=min(st+256,n); k,_=model(identity[st:en],bag[st:en],mask[st:en]); keys.append(k)
        keys=torch.cat(keys).cpu().numpy().astype(np.float32)
    return model, keys, {"best_epoch":best["epoch"],"fit_loo_coeff_rowcorr":best["score"],"history":history}


def logits(
    q: torch.Tensor,
    k: torch.Tensor,
    qfam: torch.Tensor,
    kfam: torch.Tensor,
    *,
    temperature: float,
    family_weight: float,
    self_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    out=(F.normalize(q,dim=1)@F.normalize(k,dim=1).T)/float(temperature)
    out=out+float(family_weight)*(F.normalize(qfam,dim=1)@F.normalize(kfam,dim=1).T)
    if self_idx is not None:
        rows=torch.arange(out.shape[0],device=out.device); out=out.clone(); out[rows,self_idx]=-1e9
    return out


def readout(logit: torch.Tensor, values: torch.Tensor, support: int=0) -> torch.Tensor:
    if support and support<logit.shape[1]:
        top=torch.topk(logit,k=int(support),dim=1)
        w=torch.softmax(top.values,1)
        return torch.sum(w[:,:,None]*values[top.indices],1)
    return torch.softmax(logit,1)@values


def inference_grid(
    model: DirectMILStudent,
    features: dict[str,np.ndarray],
    family: dict[str,np.ndarray],
    keys: torch.Tensor,
    memory: torch.Tensor,
    data,
    *,
    device: torch.device,
) -> tuple[dict[str,Any],list[dict[str,Any]]]:
    model.eval()
    q=torch.as_tensor(features["tune"],device=device)
    qfam=torch.as_tensor(family["tune"],device=device)
    kfam=torch.as_tensor(family["fit"],device=device)
    rows=[]; best=None
    with torch.no_grad(): ident=model(q)
    for temp in INFER_TEMPS:
        for fw in INFER_FAMILY:
            l=logits(ident,keys,qfam,kfam,temperature=temp,family_weight=fw)
            for support in INFER_SUPPORT:
                with torch.no_grad(): pred=readout(l,memory,support)
                cp=pred.cpu().numpy().astype(np.float32)
                gene=(cp@data.decoder.T+data.shift_tune_pred).astype(np.float32)
                row={"temperature":temp,"family_weight":fw,"support":support,
                     "tune_coeff_rowcorr":rowcorr_np(cp,data.coeff["tune"]),
                     "tune_PearsonDelta":float(pearson_delta(gene,data.truth_tune))}
                rows.append(row)
                if best is None or row["tune_PearsonDelta"]>best["tune_PearsonDelta"]: best=dict(row)
    assert best is not None
    return best,rows


def train_student(
    arm: StudentArm,
    features: dict[str,np.ndarray],
    family: dict[str,np.ndarray],
    teacher_keys_np: np.ndarray,
    data,
    *,
    device: torch.device,
) -> dict[str,Any]:
    seed_all(SEED+23)
    model=DirectMILStudent(features["fit"].shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD,fused=True)
    x=torch.as_tensor(features["fit"],device=device)
    fam=torch.as_tensor(family["fit"],device=device)
    keys=torch.as_tensor(teacher_keys_np,device=device)
    coeff=torch.as_tensor(data.coeff["fit"],device=device)
    memory_np=np.asarray(data.coeff["fit"],np.float32) if arm.memory=="raw" else ridge_whiten_teacher_smooth(data.coeff["fit"],teacher_keys_np)
    memory=torch.as_tensor(memory_np,device=device)
    gen=torch.Generator(device=device); gen.manual_seed(SEED+29)
    n=x.shape[0]; best=None; history=[]
    for epoch in range(1,STUDENT_EPOCHS+1):
        model.train(); order=torch.randperm(n,generator=gen,device=device); running=0.0
        for st in range(0,n,BATCH):
            idx=order[st:st+BATCH]; ident=model(x[idx])
            l=logits(ident,keys,fam[idx],fam,temperature=arm.train_temperature,family_weight=arm.train_family_weight,self_idx=idx)
            pred=readout(l,memory)
            loss_mse=F.mse_loss(pred,coeff[idx])
            loss_corr=1.0-rowcorr_t(pred,coeff[idx]).mean()
            loss_id=1.0-F.cosine_similarity(ident,keys[idx],dim=1).mean()
            loss=loss_mse+0.20*loss_corr+loss_id
            if not torch.isfinite(loss): raise RuntimeError(f"nonfinite {arm.name}")
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); opt.step()
            running+=float(loss.detach().cpu())
        if epoch==1 or epoch%STUDENT_EVAL_EVERY==0:
            tune,grid=inference_grid(model,features,family,keys,memory,data,device=device)
            row={"epoch":epoch,"loss":running/max(math.ceil(n/BATCH),1),**tune}
            history.append(row); print("RECOVERY_STUDENT",json.dumps({"arm":arm.name,**row},sort_keys=True),flush=True)
            if best is None or tune["tune_PearsonDelta"]>best["tune_PearsonDelta"]:
                best={**tune,"epoch":epoch,"state":copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()}),"grid":grid}
    assert best is not None
    return {"arm":asdict(arm),"best":{k:v for k,v in best.items() if k not in ("state","grid")},"state":best["state"],"grid":best["grid"],"history":history,"memory":memory_np}


def predict_coeff(
    result: dict[str,Any],
    split: str,
    features: dict[str,np.ndarray],
    family: dict[str,np.ndarray],
    teacher_keys_np: np.ndarray,
    *,
    device: torch.device,
) -> np.ndarray:
    model=DirectMILStudent(features["fit"].shape[1]).to(device); model.load_state_dict(result["state"]); model.eval()
    keys=torch.as_tensor(teacher_keys_np,device=device); mem=torch.as_tensor(result["memory"],device=device)
    with torch.no_grad():
        ident=model(torch.as_tensor(features[split],device=device))
        l=logits(ident,keys,torch.as_tensor(family[split],device=device),torch.as_tensor(family["fit"],device=device),
                 temperature=float(result["best"]["temperature"]),family_weight=float(result["best"]["family_weight"]),
                 self_idx=torch.arange(len(features["fit"]),device=device) if split=="fit" else None)
        pred=readout(l,mem,int(result["best"]["support"]))
    return pred.cpu().numpy().astype(np.float32)


def ridge_fit(x: np.ndarray,y: np.ndarray,alpha: float) -> np.ndarray:
    xx=np.asarray(x,np.float64); yy=np.asarray(y,np.float64)
    return np.linalg.solve(xx.T@xx+float(alpha)*np.eye(xx.shape[1]),xx.T@yy).astype(np.float32)


def gene_slopes(pred: np.ndarray,truth: np.ndarray) -> np.ndarray:
    p=np.asarray(pred,np.float64); y=np.asarray(truth,np.float64)
    s=(np.sum(p*y,0)+SLOPE_RIDGE)/(np.sum(p*p,0)+SLOPE_RIDGE)
    return np.clip(s,*SLOPE_CLIP).astype(np.float32)


def step03_select(
    coeff: dict[str,np.ndarray],
    base: dict[str,np.ndarray],
    family: dict[str,np.ndarray],
    ppi: dict[str,np.ndarray],
    ctrl: dict[str,np.ndarray],
    truth_fit: np.ndarray,
    truth_tune: np.ndarray,
) -> tuple[dict[str,Any],dict[str,np.ndarray]]:
    cz=fit_standardize(coeff["fit"],coeff["tune"],coeff["hold"])
    ctrlz=fit_standardize(ctrl["fit"],ctrl["tune"],ctrl["hold"])
    famz=fit_standardize(family["fit"],family["tune"],family["hold"])
    ppiz=fit_standardize(ppi["fit"][:,:32],ppi["tune"][:,:32],ppi["hold"][:,:32])
    modes={
        "coeff_ctrl":lambda s:np.concatenate((cz[{"fit":0,"tune":1,"hold":2}[s]],ctrlz[{"fit":0,"tune":1,"hold":2}[s]],np.ones((len(coeff[s]),1),np.float32)),1),
        "coeff_ctrl_family":lambda s:np.concatenate((cz[{"fit":0,"tune":1,"hold":2}[s]],ctrlz[{"fit":0,"tune":1,"hold":2}[s]],famz[{"fit":0,"tune":1,"hold":2}[s]],np.ones((len(coeff[s]),1),np.float32)),1),
        "coeff_ctrl_family_ppi32":lambda s:np.concatenate((cz[{"fit":0,"tune":1,"hold":2}[s]],ctrlz[{"fit":0,"tune":1,"hold":2}[s]],famz[{"fit":0,"tune":1,"hold":2}[s]],ppiz[{"fit":0,"tune":1,"hold":2}[s]],np.ones((len(coeff[s]),1),np.float32)),1),
    }
    residual=np.asarray(truth_fit-base["fit"],np.float32)
    best=None; best_beta=None
    for mode,fn in modes.items():
        xf,xt=fn("fit"),fn("tune")
        for alpha in STEP03_ALPHAS:
            beta=ridge_fit(xf,residual,alpha)
            df=xf@beta; dt=xt@beta
            for shrink in STEP03_SHRINKS:
                cf=np.asarray(base["fit"]+shrink*df,np.float32); ct=np.asarray(base["tune"]+shrink*dt,np.float32)
                for slope in (False,True):
                    slopes=gene_slopes(cf,truth_fit) if slope else np.ones(cf.shape[1],np.float32)
                    score=float(pearson_delta(ct*slopes[None,:],truth_tune))
                    row={"mode":mode,"alpha":alpha,"shrink":shrink,"slope":slope,"tune_PearsonDelta":score}
                    if best is None or score>best["tune_PearsonDelta"]:
                        best=row; best_beta=beta.copy()
    assert best is not None and best_beta is not None
    fn=modes[best["mode"]]; shrink=float(best["shrink"])
    corrected={s:np.asarray(base[s]+shrink*(fn(s)@best_beta),np.float32) for s in ("fit","tune","hold")}
    if best["slope"]:
        slopes=gene_slopes(corrected["fit"],truth_fit)
        corrected={s:np.asarray(corrected[s]*slopes[None,:],np.float32) for s in corrected}
    return best,corrected


def execute(out: Path, teacher_root: Path) -> None:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    device=torch.device("cuda"); out.mkdir(parents=True,exist_ok=True)
    stack,stack_meta=build_stack(out)
    data=_load_data(stack_root=stack,scoring_path=BASE_ROOT/"global_control_scoring_truth.npz",teacher_root=teacher_root,max_cells=MAX_CELLS,device=device)
    # _load_data itself reads only TUNE truth after the strict loader repair.
    family={s:np.asarray(data.identity[s],np.float32) for s in ("fit","tune","hold")}
    ppi=ppi112_features(stack/"family64.npz",out/"sources"/"ppi_union.npz")
    features64={s:family[s] for s in family}
    features176={s:np.concatenate((family[s],ppi[s]),1).astype(np.float32) for s in family}
    if features176["fit"].shape[1]!=176: raise RuntimeError(features176["fit"].shape)

    _,teacher_keys,tmeta=teacher_bank(data,device)
    print("RECOVERY_TEACHER_SELECTED",json.dumps(tmeta,sort_keys=True),flush=True)

    results=[]
    for arm in ARMS:
        feat=features64 if arm.width==64 else features176
        r=train_student(arm,feat,family,teacher_keys,data,device=device)
        coeff={s:predict_coeff(r,s,feat,family,teacher_keys,device=device) for s in ("fit","tune","hold")}
        with np.load(stack/"ctrl19_holdout.npz",allow_pickle=False) as z:
            decoder=np.asarray(z["cluster_decoder"],np.float32)
            ctrl={
                "fit":np.asarray(z["ctrl19_fit"],np.float32),
                "tune":np.asarray(z["cluster_probability_tune"],np.float32)@decoder,
                "hold":np.asarray(z["cluster_probability_hold"],np.float32)@decoder,
            }
        base={
            "fit":np.asarray(coeff["fit"]@data.decoder.T+data.shift_fit,np.float32),
            "tune":np.asarray(coeff["tune"]@data.decoder.T+data.shift_tune_pred,np.float32),
            "hold":np.asarray(coeff["hold"]@data.decoder.T+data.shift_hold_pred,np.float32),
        }
        step02_tune=float(pearson_delta(base["tune"],data.truth_tune))
        # FIT/TUNE truth only. HOLD remains unopened.
        with np.load(BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
            truth_fit=np.asarray(z["global_delta_fit"],np.float32)
            truth_tune=np.asarray(z["global_delta_tune"],np.float32)
        s3,corrected=step03_select(coeff,base,family,ppi,ctrl,truth_fit,truth_tune)
        record={"arm":asdict(arm),"student_best":r["best"],"step02_tune_PearsonDelta":step02_tune,
                "step03":s3,"coeff":coeff,"base":base,"corrected":corrected}
        results.append(record)
        print("RECOVERY_ARM_TUNE",json.dumps({"arm":arm.name,"student_best":r["best"],"step02_tune":step02_tune,"step03":s3},sort_keys=True),flush=True)

    ranking=sorted(
        [{"rank":0,"arm":r["arm"]["name"],"step02_tune_PearsonDelta":r["step02_tune_PearsonDelta"],"step03":r["step03"],"student_best":r["student_best"]} for r in results],
        key=lambda x:x["step03"]["tune_PearsonDelta"],reverse=True
    )
    for i,row in enumerate(ranking,1): row["rank"]=i
    write_json(out/"tune_ranking.json",ranking)
    print("RECOVERY_TUNE_FREEZE",json.dumps(ranking,sort_keys=True),flush=True)

    # First HOLD-truth read.
    with np.load(BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
        truth_hold=np.asarray(z["global_delta_hold"],np.float32)
    hold_rows=[]
    by_name={r["arm"]["name"]:r for r in results}
    for row in ranking:
        r=by_name[row["arm"]]
        h={"rank":row["rank"],"arm":row["arm"],
           "step02_hold_PearsonDelta":float(pearson_delta(r["base"]["hold"],truth_hold)),
           "step03_hold_PearsonDelta":float(pearson_delta(r["corrected"]["hold"],truth_hold)),
           "step03_tune_PearsonDelta":float(r["step03"]["tune_PearsonDelta"]),
           "step03":r["step03"],"student_best":r["student_best"]}
        hold_rows.append(h); print("RECOVERY_HOLD",json.dumps(h,sort_keys=True),flush=True)

    summary={
        "schema_version":1,
        "experiment":"direct_mil_1500_clean_recovery",
        "contract":"1500 control end-to-end; cleaned four-source Family64; regenerated 1500 teacher cell residuals; TUNE-only selection; HOLD after freeze",
        "stack":stack_meta,
        "teacher":tmeta,
        "tune_ranking":ranking,
        "hold_results":hold_rows,
        "selected":hold_rows[0],
        "historical_target":{"step02":0.5924883417873266,"step03":0.6025499488874759},
        "gaps":{"step02":hold_rows[0]["step02_hold_PearsonDelta"]-0.5924883417873266,
                "step03":hold_rows[0]["step03_hold_PearsonDelta"]-0.6025499488874759},
    }
    write_json(out/"summary.json",summary)
    print("RECOVERY_FINAL",json.dumps(summary,sort_keys=True),flush=True)


def main() -> None:
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=DEFAULT_OUT); p.add_argument("--teacher-root",type=Path,required=True)
    a=p.parse_args(); execute(a.output.resolve(),a.teacher_root.resolve())


if __name__=="__main__":
    main()
