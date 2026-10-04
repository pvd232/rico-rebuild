"""Metadata/axis verification on Actions before cross-era interventions."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from rico.experiments.archive import direct_mil_gap as gap
from rico.experiments.archive import direct_mil_gap_readout as readout
out=Path(os.environ["OUT"]);out.mkdir(parents=True,exist_ok=True)
root=readout.ROOT
for name in ("historical_student.npz","historical_family.npz"):
    with np.load(root/name,allow_pickle=True) as z:
        print("ARTIFACT",name,{k:(z[k].shape,str(z[k].dtype)) for k in z.files},flush=True)
        if "source_names" in z:print("SOURCE_NAMES",z["source_names"].tolist(),flush=True)
print("DESCRIPTOR_BUILD",(root/"historical_student_build.json").read_text(),flush=True)
with np.load(gap.panel.SOURCE/"stack/response_target_bundle.npz",allow_pickle=False) as z:
    genes=z["response_gene_ids"].astype(str);perts=z["perts_fit"].astype(str)
    print("CURRENT_BUNDLE_KEYS",z.files,flush=True)
with np.load(gap.base.BASE_ROOT/"global_control_scoring_truth.npz",allow_pickle=False) as z:
    current=np.asarray(z["global_delta_fit"],np.float32)
oldperts=readout.field("historical_coefficients.npz","perts_fit").astype(str)
ix=np.array([{p:i for i,p in enumerate(oldperts)}[p] for p in perts])
delta=readout.field("historical_fit_tune_truth.npz","delta_all_fit")[ix]
ctrl=readout.field("historical_fit_tune_truth.npz","matched_ctrl_mean_fit")[ix]
for n,v in (("delta",delta),("treated",delta+ctrl)):
    diff=v-current
    print("FIT_AXIS_FINGERPRINT",n,{"absolute":float(abs(diff).max()),
          "after_gene_constant":float(abs(diff-diff.mean(0)).max())},flush=True)
# Read only atlas var metadata through remote byte ranges; no treated-cell matrix.
import requests,io,h5py
url="https://huggingface.co/datasets/pvd232/k562-gwps-raw/resolve/c4c0363249c7770a1e3e0bd4cfcf9cc51f5f09ee/k562_gwps_essential_atlas_slim.h5ad"
response=requests.head(url,allow_redirects=True,timeout=90);response.raise_for_status()
class HTTPRanges(io.RawIOBase):
    def __init__(self):self.pos=0;self.blocks={};self.length=int(response.headers["Content-Length"])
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
                r=requests.get(response.url,headers={"Range":f"bytes={start}-{end}"},timeout=90)
                if r.status_code!=206:raise RuntimeError("Atlas range request failed")
                self.blocks[block]=r.content
            count=min(n,len(self.blocks[block])-offset)
            values.append(self.blocks[block][offset:offset+count]);self.pos+=count;n-=count
        return b"".join(values)
    def readinto(self,b):
        value=self.read(len(b));b[:len(value)]=value;return len(value)
with HTTPRanges() as source:
    with h5py.File(source,"r") as h5:
        import anndata
        try:var=anndata.io.read_elem(h5["var"])
        except AttributeError:
            from anndata._io.specs import read_elem
            var=read_elem(h5["var"])
        print("ATLAS_VAR",var.shape,list(var.columns),var.head().to_dict(),flush=True)
        var.to_csv(out/"atlas_var.tsv",sep="\t",index=True)
        mapping={str(i):str(v) for i,v in zip(var.index,var["gene_name"])} if "gene_name" in var else {}
        for col in var.columns:
            vals=var[col].astype(str).to_numpy()
            if set(genes).issubset(set(vals)):
                print("ENSEMBL_COLUMN",col,flush=True)
        oldgenes=readout.field("historical_fit_tune_truth.npz","genes_hvg").astype(str)
        # Require explicit identifier columns, exact row count, and unique match.
        columns={"__index__":var.index.astype(str).to_numpy(),**{str(c):var[c].astype(str).to_numpy() for c in var.columns}}
        candidates=[]
        for idcol,ids in columns.items():
            if len(set(ids))!=len(ids) or not set(genes).issubset(set(ids)):continue
            lookup={p:i for i,p in enumerate(ids)};idx=np.array([lookup[p] for p in genes])
            for symbolcol,symbols in columns.items():
                if np.array_equal(symbols[idx],oldgenes):candidates.append((idcol,symbolcol))
        receipt={"source_url":url,"var_sha256":gap.base.sha(out/"atlas_var.tsv"),"matches":candidates,
                 "current_gene_ids_sha256":hashlib.sha256("\n".join(genes).encode()).hexdigest(),
                 "historical_gene_symbols_sha256":hashlib.sha256("\n".join(oldgenes).encode()).hexdigest()}
        (out/"gene_axis_receipt.json").write_text(json.dumps(receipt,indent=2))
        if not candidates:raise RuntimeError("No explicit atlas identifier mapping establishes equal gene order")
        (root/"gene_axis_receipt.json").write_text(json.dumps(receipt,indent=2))
        print("GENE_AXIS_VERIFIED",receipt,flush=True)

