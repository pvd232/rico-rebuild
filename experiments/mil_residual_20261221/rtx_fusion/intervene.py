"""Project predicted profiles onto the four most similar observed FIT profiles."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .recover import PINS, SEEDS, Ranker, channels


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    for name, h in PINS.items():
        assert sha(Path(name)) == h
    z = np.load("availability.npz")
    ids = z["ids"].tolist()
    q = torch.tensor(np.flatnonzero(~z["string"]), device="cuda")
    p = np.load("physical.npz")
    idx = torch.tensor([p["hgnc_ids"].tolist().index(h) for h in ids], device="cuda")
    physical = torch.tensor(
        p["E"][:, : 6 * 2057].reshape(2057, 6, 2057), device="cuda"
    ).transpose(0, 1)
    physical = physical[:, idx][:, :, idx].log1p()
    labels = np.load("source.npz")
    ii = [labels["hgnc_ids"].tolist().index(h) for h in ids[:1703]]
    observed = torch.tensor(labels["E"][np.ix_(ii, ii)], device="cuda")
    v = observed.any(1).nonzero().flatten()
    assert (len(q), len(v)) == (175, 1526)
    assert not torch.isin(q, v).any()
    anno = torch.tensor(
        np.load("../frozen/work/priors.npz")["modern_annotations"], device="cuda"
    )
    return q, v, observed[v][:, v], physical, anno


@torch.no_grad()
def main() -> None:
    torch.use_deterministic_algorithms(True)
    spec = json.loads(Path("intervention.json").read_text())
    for name, h in spec["hashes"].items():
        assert sha(Path(name)) == h
    q, v, graph, physical, anno = inputs()
    d, m = channels(q, v, graph, physical, anno)
    covered = torch.load(
        "../dual.pt", weights_only=True, mmap=True, map_location="cpu"
    )["identity"][:, :112].cuda()
    assert torch.equal(q, (~covered.any(1)).nonzero().flatten())
    active = (d[:, :, 1:] > 0).any((1, 2))
    result = {"rows": q.cpu().numpy(), "eligible": active.cpu().numpy()}
    for name in ("mlp", "gnn"):
        preds = []
        for fold in range(5):
            states = torch.load(
                f"weights{fold}.pt", map_location="cuda", weights_only=True
            )
            for seed in SEEDS:
                net = Ranker().cuda()
                net.load_state_dict(states[f"{name}_{seed}"])
                preds.append(net(d, m, name == "gnn").softmax(1))
        profiles = torch.stack(preds).mean(0)
        # Compare interaction profiles, not partner identities. Restrict references
        # to visible FIT genes. Weak matches shrink towards a zero direct block.
        similarity = F.normalize(profiles) @ F.normalize(graph).T
        vals, j = similarity.topk(4, dim=1)
        weights = F.normalize(vals, p=1, dim=1) * vals[:, :1]
        block = (weights[:, :, None] * covered[v[j]]).sum(1)
        block[~active] = 0
        assert torch.isfinite(block).all()
        imputed = torch.zeros_like(covered)
        imputed[q] = block
        result[name] = imputed.cpu().numpy()
        result[name + "_neighbors"] = v[j].cpu().numpy()
        result[name + "_cosine"] = vals.cpu().numpy()
        result[name + "_top_partners"] = (
            v[profiles.topk(4, dim=1).indices].cpu().numpy()
        )
        result[name + "_profiles"] = profiles.cpu().numpy()
        print(name, int(active.sum()), vals[q >= 1703, 0].tolist(), flush=True)
    np.savez("blocks.npz", **result)
    # Run an isolated copy of the unchanged checkpoint replay. Verify the baseline
    # first. All interventions hold FIT donors, teacher and graph fixed.
    source = Path("../frozen/arm/predict.py").read_text()
    start = source.index('        with patch.object(inference, "recover", capture):')
    end = source.index('    np.savez(folder/"predictions.npz",**outputs)')
    old = source[start:end]
    addition = """
        saved_control=np.load(folder/"predictions.npz")[split]
        np.testing.assert_allclose(outputs[split],saved_control,atol=1e-6,rtol=1e-5)
        current=env.context["student_features"][split]
        original=current.clone()
        lo,hi={"tune":(1703,1785),"hold":(1785,2057)}[split]
        eligible=~original[:,256:368].any(1)
        assert eligible.sum()==(2 if split=="tune" else 5)
        for name in ("mlp","gnn","shuffled"):
            refill=torch.tensor(np.load("../recovery/blocks.npz")["gnn" if name=="shuffled" else name][lo:hi],device="cuda")
            assert not refill[~eligible].any()
            if name=="shuffled":
                refill[eligible]=refill[eligible].roll(1,0)
            current[:,256:368]=original[:,256:368]+refill
            parts.clear()
            with patch.object(inference,"recover",capture):
                inference.predict_split(model,env,split,torch.as_tensor(rows,device="cuda"))
            new=torch.cat(parts).cpu().numpy()
            np.testing.assert_allclose(new[~eligible.cpu().numpy()],saved_control[~eligible.cpu().numpy()],atol=1e-6,rtol=1e-5)
            assert np.isfinite(new).all()
            outputs[split+"_"+name]=new[eligible.cpu().numpy()]
            current.copy_(original)
        outputs[split]=saved_control[eligible.cpu().numpy()]
        outputs[split+"_names"]=outputs[split+"_names"][eligible.cpu().numpy()]
    np.savez("../recovery/response_"+str(seed)+".npz",**outputs)

if __name__=="__main__": replay()
"""
    target = Path("../frozen/arm/probe_recovered.py")
    text = source[:start] + old + addition
    compile(text, str(target), "exec")
    target.write_text(text)


if __name__ == "__main__":
    main()
