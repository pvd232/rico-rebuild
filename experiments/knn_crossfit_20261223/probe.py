"""Cross-fit the KNN readout against the historical matched residual bank."""
import hashlib
import sys
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path.home() / "Library/Application Support/RICO"
FIT = 1703
KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SEED = 1223

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected source digest {path}")

def standardize(x, train, floor=1e-6):
    mean = x[train].mean(0)
    sd = x[train].std(0)
    z = (x-mean)/np.maximum(sd,floor)
    z[:,sd==0] = 0
    return z

def cosine_rank(x, train, queries):
    norm = np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    z = x/norm
    return train[np.argsort(-(z[queries]@z[train].T),axis=1,kind="stable")[:,:max(KS)]]

def pd(pred, truth):
    p = pred.astype("f8")
    t = truth.astype("f8")
    p -= p.mean(1,keepdims=True)
    t -= t.mean(1,keepdims=True)
    return np.sum(p*t,axis=1)/np.maximum(np.linalg.norm(p,axis=1)*np.linalg.norm(t,axis=1),1e-12)

def score_grid(ranks, y, truth, ks):
    sums = np.zeros((len(ranks),y.shape[1]),np.float64)
    scores = {}
    for j in range(max(ks)):
        sums += y[ranks[:,j]]
        k = j+1
        if k in ks:
            scores[k] = pd(sums/k,truth)
    return scores

def family(x, memory, train):
    sd = x[train].std(0)
    z = standardize(x,train,max(1e-6,.01*np.sqrt(np.mean(sd**2))))
    z -= z[train].mean(0)
    z /= np.sqrt(z.shape[1])
    m = memory[train].astype("f8")
    m -= m.mean(0)
    u,s,v = np.linalg.svd(m,full_matrices=False)
    target = m@v[:64].T/np.maximum(s[:64],1e-6)
    a = z[train]
    gram = a@a.T
    gram.flat[::len(gram)+1] += 100000.0 / x.shape[1]
    coeff = np.linalg.solve(gram,target-target.mean(0))
    return standardize((z@a.T)@coeff,train)

def svd256(x, train):
    z = standardize(x,train)
    f = z[train]
    eig,u = np.linalg.eigh(f@f.T)
    p = f.T@u[:,-256:] / np.sqrt(np.maximum(eig[-256:],1e-12))
    return standardize(z@p,train)

def main():
    prior = ROOT/"hopfield-fresh-1223/payload/priors.npz"
    values = ROOT/"neighborhood180-replay-1221/sensitivity/independent/response_data.pt"
    dep = ROOT/"string112-1221-2106/frozen/work/sensitivity/independent/dependency.pt"
    verify(prior,"112f962344d880ee80acf1e623aa5c7374a9560956fedda9be207e6536a8ff94")
    verify(values,"863d1598db88156453882313bf1f8e57cb5116f58964fd8cadaa2cf28efff5e1")
    verify(dep,"0ac662d97f31ea97e04e60a349553f3e41f58b60fcdf2b1f0c9ced62b772540e")
    d=torch.load(values,weights_only=True,map_location="cpu",mmap=True)["data"]
    y=d["response_deltas"].numpy()
    x=np.load(prior,allow_pickle=False)["modern_annotations"].astype("f8")
    memory=torch.load(dep,weights_only=True,map_location="cpu",mmap=True)["memory"].numpy()
    ids=d["perturbations"]
    splits={}
    for split, sha, sl in (("tune","f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",slice(1703,1785)),("hold","574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",slice(1785,2057))):
        path=ROOT/f"hopfield-fresh-1223/payload/{split}.npz"
        verify(path,sha)
        z=np.load(path,allow_pickle=False)
        np.testing.assert_array_equal(z["perts"],ids[split])
        splits[split]=(np.arange(2057)[sl], z["historical"])
    folds=np.array_split(np.random.default_rng(SEED).permutation(FIT),5)
    all_fit=np.arange(FIT)
    result_path=Path(__file__).with_name('results.json')
    results=json.loads(result_path.read_text())['results'] if len(sys.argv)>1 and result_path.exists() else {}
    transforms={
        "annotations": lambda t: standardize(x,t),
        "svd256": lambda t: svd256(x,t),
        "family64": lambda t: family(x,memory,t),
    }
    for name, transform in transforms.items():
        if len(sys.argv)>1 and name not in sys.argv[1:]:
            continue
        oof={k:np.empty(FIT) for k in KS}
        for test in folds:
            train=np.setdiff1d(all_fit,test)
            z=transform(train)
            ranks=cosine_rank(z,train,test)
            assert not np.isin(ranks,test).any()
            for k,v in score_grid(ranks,y,y[test],KS).items():
                oof[k][test]=v
        cv={k:float(v.mean()) for k,v in oof.items()}
        k=max(KS,key=lambda k:(cv[k],-k))
        z=transform(all_fit)
        row={"selected_k":k,"fit_crossfit":cv,"eval":{}}
        for split,(queries,truth) in splits.items():
            ranks=cosine_rank(z,all_fit,queries)
            scores=score_grid(ranks,y,truth,tuple(sorted({k,32})))
            row["eval"][split]={"selected":float(scores[k].mean()),"fixed_32":float(scores[32].mean())}
        results[name]=row
        print(name,json.dumps(row),flush=True)
    out={"fold_seed":SEED,"folds":[a.tolist() for a in folds],"candidates":KS,"values_sha":digest(values),"prior_sha":digest(prior),"dependency_sha":digest(dep),"results":results}
    Path(__file__).with_name("results.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
