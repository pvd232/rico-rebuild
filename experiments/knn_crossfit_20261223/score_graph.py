"""Conditional FIT-only KNN tuning on frozen graph-query features."""
import hashlib, io, json, tarfile
from pathlib import Path
import numpy as np
import torch
from probe import ROOT, FIT, KS, SEED, verify, cosine_rank, score_grid, standardize

def main():
    base=Path(__file__).parent
    values=ROOT/"neighborhood180-replay-1221/sensitivity/independent/response_data.pt"
    verify(values,"863d1598db88156453882313bf1f8e57cb5116f58964fd8cadaa2cf28efff5e1")
    packet=torch.load(values,weights_only=True,map_location="cpu",mmap=True)["data"]
    y=packet["response_deltas"].numpy()
    ids=packet["perturbations"]
    archive=base/"graph_features.tgz"
    all_fit=np.arange(FIT)
    folds=np.array_split(np.random.default_rng(SEED).permutation(FIT),5)
    representations={}
    feature_digests={}
    with tarfile.open(archive,"r:gz") as t:
        for seed in (123464,123465,123466):
            prefix=f"run_original_G/b_{seed}/graph_readout"
            raw=t.extractfile(prefix+".npz").read()
            digest=hashlib.sha256(raw).hexdigest()
            assert t.extractfile(prefix+".sha").read().decode().split()[0]==digest
            feature_digests[str(seed)]=digest
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                for split in ("fit","tune","hold"):
                    np.testing.assert_array_equal(z[split+"_ids"],ids[split])
                for mode in ("graph","off"):
                    x=np.concatenate([z[f"{split}_{mode}"] for split in ("fit","tune","hold")]).astype("f8")
                    assert x.shape==(2057,128) and np.isfinite(x).all()
                    representations[mode,seed]=x

    # Selection uses only FIT labels, with all held fold donors excluded from KNN.
    selection={}
    for mode in ("graph","off"):
        scores={}
        for seed in (123464,123465,123466):
            x=representations[mode,seed]
            oof={k:np.empty(FIT) for k in KS}
            for fold in folds:
                train=np.setdiff1d(all_fit,fold)
                ranks=cosine_rank(standardize(x,train),train,fold)
                assert not np.isin(ranks,fold).any()
                for k,v in score_grid(ranks,y,y[fold],KS).items():
                    oof[k][fold]=v
            scores[str(seed)]={k:float(v.mean()) for k,v in oof.items()}
        means={k:float(np.mean([v[k] for v in scores.values()])) for k in KS}
        k=max(KS,key=lambda k:(means[k],-k))
        selection[mode]={"k":k,"cv_seed":scores,"cv_mean":means}
        print("FIT selected",mode,k,means[k],flush=True)
    # Only after both choices are frozen, read TUNE and HOLD outcomes.
    splits={}
    for split,digest,rows in (("tune","f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",np.arange(1703,1785)),("hold","574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",np.arange(1785,2057))):
        p=ROOT/f"hopfield-fresh-1223/payload/{split}.npz"
        verify(p,digest)
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["perts"],ids[split])
            splits[split]=(rows,z["historical"])
    for mode,row in selection.items():
        k=row["k"]
        results={}
        for seed in (123464,123465,123466):
            x=standardize(representations[mode,seed],all_fit)
            results[str(seed)]={}
            for split,(rows,truth) in splits.items():
                vals=score_grid(cosine_rank(x,all_fit,rows),y,truth,tuple(sorted({32,k})))
                results[str(seed)][split]={"selected":float(vals[k].mean()),"fixed_32":float(vals[32].mean())}
        row["scores"]=results
        row["means"]={split:{key:float(np.mean([v[split][key] for v in results.values()])) for key in ("selected","fixed_32")} for split in splits}
    result={"design":"FIT-only KNN readout cross-validation conditional on frozen graph-trained representations; not end-to-end graph cross-fitting","fold_seed":SEED,"k_candidates":KS,"feature_sha256":feature_digests,"source_archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"results":selection}
    (base/"graph_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
