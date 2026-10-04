"""Seven-block historical builder method over pinned current biological sources."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from rico.experiments.archive import direct_mil_gap as gap
panel,base=gap.panel,gap.base
SPLITS=("fit","tune","hold")
def standard(rows):return {s:panel.domain_module.fit_standardize(rows["fit"],v) for s,v in rows.items()}
def normalized(rows):return {s:(v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)).astype(np.float32) for s,v in rows.items()}
def pca(rows,rank):
    z=standard(rows);base.seed_all(0)
    x=torch.tensor(z["fit"],device="cuda");q=min(rank,len(x)-1,x.shape[1])
    _,_,v=torch.pca_lowrank(x,q=q,center=True,niter=2)
    pivot=v.abs().argmax(0);sign=v[pivot,torch.arange(q,device="cuda")].sign();sign[sign==0]=1
    v=v*sign
    return {s:(torch.tensor(arr,device="cuda")@v).cpu().numpy().astype(np.float32) for s,arr in z.items()}
def run(args):
    data=gap.context(args);gap.replay(argparse.Namespace(out=args.out/"input_baseline"),data)
    root=gap.ROOT/"materialized"
    manifest=panel.read_json("configs/direct_mil_gap_materialized_inputs.json")
    hashes={r["name"]:r["sha256"] for r in manifest["files"]}
    used={}
    def load(name):
        path=root/name
        if base.sha(path)!=hashes[name]:raise RuntimeError("Pinned biological source hash mismatch")
        with np.load(path,allow_pickle=False) as z:
            E=np.asarray(z["E"],np.float32);mask=np.asarray(z["mask"],bool);axis=z["hgnc_ids"].astype(str)
        E=E.copy();E[~mask]=0.;lookup={x:i for i,x in enumerate(axis)}
        rows={s:E[[lookup[str(g)] for g in data["hgnc_ids"][s]]] for s in SPLITS}
        used[name]={"sha256":hashes[name],"shape":list(E.shape)}
        return rows
    regulatory=[normalized(load("priors/"+name+".npz")) for name in ("gene_family","protein_domains","subcellular","pathway_hallmark")]
    regulatory={s:np.concatenate([r[s] for r in regulatory],axis=1) for s in SPLITS}
    raw_ppi=normalized(load("corrected/ppi_union.npz"))
    blocks={"corum":load("priors/corum.npz"),"ppi_spectral":load("corrected/ppi_spectral.npz"),
        "joung_ppr_src":normalized(load("grn/ppi_joung_src.npz")),"joung_ppr_snk":normalized(load("grn/ppi_joung_sink.npz")),
        "joung_ripple":load("grn/ppi_joung_ripple.npz"),"regulatory_no_corum":pca(regulatory,512),"interaction":pca(raw_ppi,256)}
    features=standard({s:np.concatenate([b[s] for b in blocks.values()],axis=1) for s in SPLITS})
    x={s:torch.tensor(np.concatenate([v,np.ones((len(v),1),np.float32)],axis=1),device="cuda") for s,v in features.items()}
    penalty=[]
    for name,b in blocks.items():penalty.extend([.25 if name=="ppi_spectral" else 1.]*b["fit"].shape[1])
    penalty.append(0.)
    y=data["memory"];gram=x["fit"].T@x["fit"]+torch.diag(torch.tensor(penalty,device="cuda")*10000.)
    beta=torch.linalg.solve(gram,x["fit"].T@y)
    coeff={s:(v@beta).cpu().numpy().astype(np.float32) for s,v in x.items()}
    z=standard(coeff);mean=z["fit"].mean(0,keepdims=True)
    _,_,vt=np.linalg.svd((z["fit"]-mean).astype(np.float64),full_matrices=False);basis=vt[:64].T.astype(np.float32)
    family=standard({s:((v-mean)@basis).astype(np.float32) for s,v in z.items()})
    interaction=standard(pca(raw_ppi,112))
    folder=args.out/"requested_inputs";folder.mkdir(parents=True)
    arrays={**{"family_"+s:v for s,v in family.items()},**{"interaction_"+s:v for s,v in interaction.items()},
            **{"perts_"+s:data["perts"][s] for s in SPLITS}}
    np.savez_compressed(folder/"descriptor.npz",**arrays)
    report={"contract":"Seven-block grouped ridge then FIT predicted-coefficient PCA64; separate physical-PPI PCA112",
        "classification":"Historical builder method on current pinned biological arrays; not the selected historical 144+32 bytes",
        "source_commit":os.environ["GITHUB_SHA"],"github_run_id":os.environ["GITHUB_RUN_ID"],"sources":used,
        "source_widths":{n:b["fit"].shape[1] for n,b in blocks.items()},
        "ridge_scale":10000.,"penalties":{n:.25 if n=="ppi_spectral" else 1. for n in blocks},
        "regulatory_rank":512,"interaction_family_rank":256,"interaction_append_rank":112,"pca_seed":0,"pca_niter":2,
        "response_target_sha256":base.sha(args.stack/"response_target_bundle.npz"),
        "descriptor_sha256":base.sha(folder/"descriptor.npz"),"FIT_plus_TUNE_refit":False,
        "HOLD_response_truth_access_before_freeze":False,
        "differences_from_archived_inputs":["Current regenerated priors and corrected physical PPI",
            "Current repaired PPI+Joung diffusion without response-supervised historical completion",
            "Current FIT coefficient target geometry"],
        "tune_coefficient_rowcorr":float(panel.pearson_rows(coeff["tune"],np.load(args.stack/"response_target_bundle.npz")["coefficient_targets_tune"]).mean())}
    base.write_json(folder/"build.json",report)
    print("REQUESTED_SEVEN_BLOCK_BUILT",json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args())

