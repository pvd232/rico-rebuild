"""Trace frozen HOLD truth differences; Actions-only diagnostic, no model fitting."""
import argparse, hashlib, io, json, os, platform
from pathlib import Path
import h5py, numpy as np, requests
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_readout as ro

def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+"\n")
def description(a):
    d={"shape":list(a.shape),"dtype":str(a.dtype)}
    if a.size<30:d["value"]=a.tolist()
    elif a.dtype.kind in "biuf":d.update(min=float(a.min()),max=float(a.max()),mean=float(a.mean()))
    else:d["head"]=a.ravel()[:8].astype(str).tolist()
    return d

class HTTPRanges(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0;self.blocks={};self.downloaded=0
        r=requests.head(url,allow_redirects=True,timeout=90);r.raise_for_status()
        self.resolved=r.url;self.length=int(r.headers["Content-Length"])
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.length+offset
        return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.length-self.pos,self.length-self.pos);values=[]
        while n:
            size=1024*1024;block=self.pos//size;offset=self.pos%size
            if block not in self.blocks:
                start=block*size;end=min(self.length,start+size)-1
                r=requests.get(self.resolved,headers={"Range":f"bytes={start}-{end}"},timeout=90)
                if r.status_code!=206:raise RuntimeError("Atlas range request failed")
                self.blocks[block]=r.content;self.downloaded+=len(r.content)
            count=min(n,len(self.blocks[block])-offset)
            if count<=0:raise RuntimeError("Empty HTTP range")
            values.append(self.blocks[block][offset:offset+count]);self.pos+=count;n-=count
        return b"".join(values)
    def readinto(self,b):
        value=self.read(len(b));b[:len(value)]=value;return len(value)

def main(args):
    assert os.environ.get("GITHUB_ACTIONS") and platform.node()=="mantra-rico-l4-regular-2"
    args.out.mkdir(parents=True,exist_ok=False)
    paths={"current":gap.base.BASE_ROOT/"global_control_scoring_truth.npz",
           "historical":ro.ROOT/"historical_hold_truth.npz",
           "historical_fit_tune":ro.ROOT/"historical_fit_tune_truth.npz"}
    arrays={};report={"github_run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"inputs":{}}
    for role,path in paths.items():
        with np.load(path,allow_pickle=True) as z:arrays[role]={k:z[k] for k in z.files}
        report["inputs"][role]={"path":str(path),"sha256":gap.base.sha(path),"arrays":{k:description(a) for k,a in arrays[role].items()}}
    write(args.out/"initial_inspection.json",report)
    print("TRUTH_INPUTS",json.dumps(report),flush=True)
    current=arrays["current"];old=arrays["historical"]
    with np.load(ro.ROOT/"historical_coefficients.npz",allow_pickle=True) as z:perts=z["perts_hold"].astype(str)
    lookup={p:i for i,p in enumerate(perts)}
    ix=np.array([lookup[p] for p in current["perts_hold"].astype(str)])
    diff=old["delta_all_hold"][ix].astype(np.float64)-current["global_delta_hold"]
    report["difference"]={"maximum_absolute":float(abs(diff).max()),"rms":float(np.sqrt((diff**2).mean())),
        "after_gene_constant_maximum_absolute":float(abs(diff-diff.mean(0)).max()),
        "after_gene_constant_rms":float(np.sqrt(((diff-diff.mean(0))**2).mean()))}
    print("TRUTH_DIFF",json.dumps(report["difference"]),flush=True)
    url="https://huggingface.co/datasets/pvd232/k562-gwps-raw/resolve/c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee/k562_gwps_essential_atlas_slim.h5ad"
    from anndata.io import read_elem
    with HTTPRanges(url) as source:
        with h5py.File(source,"r") as h5:
            var=read_elem(h5["var"]);obs=read_elem(h5["obs"])
            uns=read_elem(h5["uns"]) if "uns" in h5 else {}
            meta={"url":url,"bytes":source.length,"top_keys":list(h5),"obs_shape":list(obs.shape),
                "obs_columns":list(obs.columns),"var_shape":list(var.shape),"var_columns":list(var.columns),
                "uns":{k:description(np.asarray(v)) if not isinstance(v,dict) else v for k,v in uns.items()},
                "X_type":str(type(h5["X"])),"X_attrs":dict(h5["X"].attrs),
                "layers":list(h5["layers"]) if "layers" in h5 else []}
            obs.to_csv(args.out/"historical_atlas_obs.tsv.gz",sep="\t")
            var.to_csv(args.out/"historical_atlas_var.tsv",sep="\t")
            for key in ("gene","gene_target","qc_pass","qc","control","condition"):
                if key in obs:meta[key+"_counts"]=obs[key].astype(str).value_counts().to_dict()
            meta["range_bytes_read"]=source.downloaded
            report["historical_atlas"]=meta
            print("ATLAS_METADATA",json.dumps({k:v for k,v in meta.items() if not k.endswith("_counts")},default=str),flush=True)
    write(args.out/"truth_inspection.json",report)
    write(args.out/"runner_verification.json",{"verified":True,"stage":"diagnostic inspection only","github_run_id":os.environ["GITHUB_RUN_ID"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args())
