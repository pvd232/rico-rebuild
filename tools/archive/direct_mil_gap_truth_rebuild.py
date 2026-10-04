"""Reconstruct both frozen truth matrices from pinned single-cell atlases."""
import argparse, concurrent.futures, hashlib, json, os, platform, subprocess, time
from pathlib import Path
import anndata as ad, h5py, numpy as np, requests
from anndata.io import read_elem
from scipy import sparse
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_readout as ro

def write(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+"\n")
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()
def download(url,path,expected):
    if path.exists() and sha(path)==expected:return
    r=requests.head(url,allow_redirects=True,timeout=90);r.raise_for_status()
    length=int(r.headers["Content-Length"]);chunk=16*1024*1024
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as f:f.truncate(length)
    fd=os.open(path,os.O_WRONLY)
    def part(start):
        end=min(length,start+chunk)-1
        for trial in range(5):
            try:
                q=requests.get(r.url,headers={"Range":f"bytes={start}-{end}"},timeout=180)
                if q.status_code!=206 or len(q.content)!=end-start+1:raise RuntimeError("Invalid range")
                os.pwrite(fd,q.content,start);return len(q.content)
            except Exception:
                if trial==4:raise
        return 0
    done=0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for size in pool.map(part,range(0,length,chunk)):
                done+=size
                if done//chunk%64==0:print("DOWNLOAD",done,length,flush=True)
    finally:os.close(fd)
    assert sha(path)==expected,"Historical atlas hash mismatch"

def summarize(a,b):
    d=np.asarray(a,np.float64)-np.asarray(b,np.float64)
    return {"maximum_absolute":float(abs(d).max()),"rms":float(np.sqrt(np.mean(d*d)))}
def mean_from_sums(sums,counts):
    assert (counts>0).all()
    return (sums/counts[:,None]).astype(np.float32)
def pd(pred,truth):
    a=np.asarray(pred,np.float64);b=np.asarray(truth,np.float64)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    return float(np.mean(np.sum(a*b,1)/np.maximum(np.sqrt(np.sum(a*a,1)*np.sum(b*b,1)),1e-12)))

def main(args):
    assert os.environ.get("GITHUB_ACTIONS") and platform.node()=="mantra-rico-l4-regular-2"
    args.out.mkdir(parents=True,exist_ok=False)
    cache=gap.ROOT/"truth_inputs";cache.mkdir(exist_ok=True)
    current_path=cache/"K562_essential_slim_log1p.h5ad"
    if not current_path.exists():
        subprocess.run(["gcloud","storage","cp","gs://mantra-mlfg-prod-uscentral1-8e7a/rico_gap_inputs/20260926/truth_audit/K562_essential_slim_log1p.h5ad",str(current_path)],check=True)
    assert sha(current_path)=="9438ee7004c2f68b2bdeb98a6216b5218a89417d4d95cddce431aaca2f74b45b"
    old_path=Path("/dev/shm/direct_mil_truth/historical_atlas.h5ad")
    url="https://huggingface.co/datasets/pvd232/k562-gwps-raw/resolve/c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee/k562_gwps_essential_atlas_slim.h5ad"
    download(url,old_path,"51d6c7ecb349d34ec4c0e1bfb44a6d832e4113b26f46a319fc7993c028a5f060")
    with np.load(gap.base.BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
        truth={k:z[k] for k in z.files}
    with np.load(ro.ROOT/"historical_hold_truth.npz",allow_pickle=True) as z:oldtruth={k:z[k] for k in z.files}
    ordered=["non-targeting"]+sum([truth["perts_"+s].astype(str).tolist() for s in ("fit","tune","hold")],[])
    labels={p:i for i,p in enumerate(ordered)}
    with h5py.File(current_path,"r") as h:
        current_obs=read_elem(h["obs"]);current_var=read_elem(h["var"]);current_uns=read_elem(h["uns"])
        cx=read_elem(h["X"])
    with h5py.File(old_path,"r") as h:
        old_obs=read_elem(h["obs"]);old_var=read_elem(h["var"])
    assert current_obs.index.is_unique and old_obs.index.is_unique
    old_lookup={str(p):i for i,p in enumerate(old_obs.index)}
    current_to_old=np.array([old_lookup[str(p)] for p in current_obs.index])
    old_to_current=np.full(len(old_obs),-1,dtype=np.int64);old_to_current[current_to_old]=np.arange(len(current_obs))
    current_genes={str(g):i for i,g in enumerate(current_var.index)}
    old_genes={str(g):i for i,g in enumerate(old_var["gene_id"])}
    ci=np.array([current_genes[g] for g in truth["response_gene_ids"].astype(str)])
    oi=np.array([old_genes[g] for g in truth["response_gene_ids"].astype(str)])
    assert np.array_equal(old_var.index[oi].astype(str),oldtruth["genes_hvg"].astype(str))
    current_encoded=np.array([labels[str(p)] for p in current_obs["gene"].astype(str)])
    old_encoded=np.array([labels[str(p)] for p in old_obs["gene"].astype(str)])
    qc=old_obs["qc_pass_minimal"].to_numpy(bool)
    old_counts=np.bincount(old_encoded[qc],minlength=len(ordered))
    current_counts=np.bincount(current_encoded,minlength=len(ordered))
    assert np.array_equal(old_obs.iloc[current_to_old]["gene"].astype(str),current_obs["gene"].astype(str))
    shape=(len(ordered),len(ci))
    old_sums=np.zeros(shape,np.float64);selected_sums=np.zeros(shape,np.float64);current_sums=np.zeros(shape,np.float64)
    cx=cx[:,ci]
    for start in range(0,len(current_obs),1024):
        block=cx[start:start+1024]
        block=block.toarray() if sparse.issparse(block) else np.asarray(block)
        np.add.at(current_sums,current_encoded[start:start+1024],block.astype(np.float64))
    expression_max=0.;expression_ss=0.;expression_n=0
    with h5py.File(old_path,"r") as h:
        x=h["X"]
        for start in range(0,len(old_obs),2048):
            stop=min(len(old_obs),start+2048);old_block=np.asarray(x[start:stop,:],np.float32)[:,oi]
            q=qc[start:stop]
            np.add.at(old_sums,old_encoded[start:stop][q],old_block[q].astype(np.float64))
            mapping=old_to_current[start:stop];kept=mapping>=0
            np.add.at(selected_sums,old_encoded[start:stop][kept],old_block[kept].astype(np.float64))
            current_block=cx[mapping[kept]]
            current_block=current_block.toarray() if sparse.issparse(current_block) else np.asarray(current_block)
            diff=old_block[kept].astype(np.float64)-current_block
            expression_max=max(expression_max,float(abs(diff).max()))
            expression_ss+=float(np.sum(diff*diff));expression_n+=diff.size
            if start%(2048*32)==0:print("AGGREGATE",start,len(old_obs),flush=True)
    old_means=mean_from_sums(old_sums,old_counts)
    selected_means=mean_from_sums(selected_sums,current_counts)
    current_means=mean_from_sums(current_sums,current_counts)
    hold_start=1+len(truth["perts_fit"])+len(truth["perts_tune"])
    old_d=old_means[hold_start:]-old_means[0]
    sel_d=selected_means[hold_start:]-selected_means[0]
    new_d=current_means[hold_start:]-current_means[0]
    old_ix=np.array([{str(p):i for i,p in enumerate(oldtruth["perts_hold"])}[str(p)] for p in truth["perts_hold"]])
    archived=oldtruth["delta_all_hold"][old_ix]
    count_rows=[]
    for i,p in enumerate(ordered):
        count_rows.append({"perturbation":p,"historical":int(old_counts[i]),"current":int(current_counts[i]),"removed":int(old_counts[i]-current_counts[i])})
    write(args.out/"cell_counts.json",count_rows)
    removed=old_to_current<0
    old_obs.loc[removed].to_csv(args.out/"excluded_cells.tsv.gz",sep="\t")
    report={"github_run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],
        "inputs":{"current_atlas":{"sha256":sha(current_path),"path":str(current_path),"bytes":current_path.stat().st_size},
                  "historical_atlas":{"sha256":sha(old_path),"url":url,"bytes":old_path.stat().st_size}},
        "current_atlas_metadata":current_uns,"current_var_shape":list(current_var.shape),
        "old_cells":len(old_obs),"current_cells":len(current_obs),"excluded_cells":int(removed.sum()),
        "old_qc_pass_count":int(qc.sum()),"current_is_subset_of_old":True,
        "shared_cell_expression_difference":{"max_absolute":expression_max,"rms":float(np.sqrt(expression_ss/expression_n)),"elements_compared":expression_n},
        "historical_rebuild":summarize(old_d,archived),"current_rebuild":summarize(new_d,truth["global_delta_hold"]),
        "historical_expression_current_cell_selection":summarize(sel_d,truth["global_delta_hold"]),
        "old_control_rebuild":summarize(old_means[0],oldtruth["global_ctrl_mean"]),
        "control_change":summarize(old_means[0],current_means[0]),
        "treated_mean_change":summarize(old_means[hold_start:],current_means[hold_start:]),
        "hold_cells_historical":int(old_counts[hold_start:].sum()),"hold_cells_current":int(current_counts[hold_start:].sum()),
        "control_cells_historical":int(old_counts[0]),"control_cells_current":int(current_counts[0]),
        "hold_perts_with_count_change":int(np.count_nonzero(old_counts[hold_start:]!=current_counts[hold_start:]))}
    np.savez_compressed(args.out/"reconstructed_means.npz",perts=np.asarray(ordered),historical=old_means,
        historical_with_current_cell_selection=selected_means,current=current_means,old_counts=old_counts,current_counts=current_counts)
    write(args.out/"truth_reconstruction.json",report)
    print("RECONSTRUCTION",json.dumps(report),flush=True)
    write(args.out/"runner_verification.json",{"verified":True,"scope":"Hash-pinned reconstruction diagnostic","source_commit":os.environ["GITHUB_SHA"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args())
