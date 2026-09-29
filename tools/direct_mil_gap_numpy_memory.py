"""Historical memory arithmetic under the explicitly pinned NumPy runtime."""
import hashlib,json,os,platform
from pathlib import Path
import numpy as np
if not os.environ.get("GITHUB_ACTIONS") or platform.node()!="mantra-rico-l4-regular-2":raise RuntimeError("Actions L4 only")
out=Path(os.environ["OUT"])
with np.load(out/"inputs.npz",allow_pickle=False) as z:
    memory=z["raw_memory"].astype(np.float64);key=z["teacher_raw"].astype(np.float32)
mean=memory.mean(0,keepdims=True);std=np.maximum(memory.std(0,keepdims=True),1e-6)
x=(memory-mean)/std;cov=x.T@x/max(len(x)-1,1)
eig,vec=np.linalg.eigh(cov);order=np.argsort(eig)[::-1];eig=np.maximum(eig[order],0);vec=vec[:,order]
value=(((x@vec*np.sqrt(eig/(eig+1)))@vec.T)*std+mean).astype(np.float32)
for _ in range(2):key=key/np.maximum(np.linalg.norm(key,axis=1,keepdims=True),1e-8)
sim=key@key.T;np.fill_diagonal(sim,-1e9);neighbors=np.argsort(-sim,axis=1)[:,:4]
weights=np.exp(np.take_along_axis(sim,neighbors,axis=1)).astype(np.float32)
weights/=np.maximum(weights.sum(1,keepdims=True),1e-8)
value=(.7*value+.3*(weights[:,:,None]*value[neighbors]).sum(1)).astype(np.float32)
np.save(out/"old_numpy_memory.npy",value)
h=hashlib.sha256();h.update(str(value.dtype).encode());h.update(json.dumps(list(value.shape),separators=(",",":")).encode());h.update(np.ascontiguousarray(value).view(np.uint8))
record={"numpy":np.__version__,"python":platform.python_version(),"array_sha256":h.hexdigest(),
    "expected_archived_sha256":"520e59fa56b737d36365a161e6308b962e23537c3b6444191cef8a758b6546b6"}
(out/"old_numpy_memory_receipt.json").write_text(json.dumps(record,indent=2))
print("OLD_NUMPY_MEMORY",json.dumps(record),flush=True)
