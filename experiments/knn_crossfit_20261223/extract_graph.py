"""Frozen graph readout only. Run in the restored G checkpoint worktree."""
from pathlib import Path
source = Path("arm/predict.py").read_text()
# A replay must use checkpoint state, not a newly generated SVD.
old = """        x, w = initialize(PRIOR, arm, seed)
        start = normalize(x @ w)
        for field in ("family", "student_family", "proxy_family"):
            torch.testing.assert_close(state[field], start, atol=1e-6, rtol=1e-5)
"""
new = """        x = raw_fit.annotation_matrix(PRIOR)
        inactive = x[:FIT].abs().amax(0) == 0
        assert int(inactive.sum()) == 403
        x[:, inactive] = 0
        x = (x / x.shape[1] ** 0.5).float()
        start = state["family"]
        assert start.shape == (2057,256) and torch.isfinite(start).all()
        for field in ("student_family", "proxy_family"):
            assert torch.equal(state[field], start), field
        w = ck["model"]["step_weight"].detach().clone()
        assert w.shape == (x.shape[1], 256) and torch.isfinite(w).all()
"""
assert source.count(old)==1
source = source.replace(old,new)
old_attach = '        raw_fit.attach(model, seed, str(PRIOR), arm)'
new_attach = """        with patch.object(raw_fit, "initialize", return_value=(x,w)):
            raw_fit.attach(model, seed, str(PRIOR), arm)"""
assert source.count(old_attach)==1
source = source.replace(old_attach,new_attach)
before = "    outputs={}"
assert source.count(before) == 1
source = source[:source.index(before)] + """    model.eval()
    output = {}
    for split in ("fit", "tune", "hold"):
        features = raw_fit.features(model, env, split)
        rows = torch.arange(len(features), device=features.device)
        on, off = [], []
        for ix in rows.split(64):
            identity = features[ix]
            graph = inference.prepare(env.episodes, env.episodes.roots[split][ix])
            on.append(model.query(identity, graph).cpu().numpy())
            off.append(model.core.student(identity).cpu().numpy())
        output[split + "_graph"] = np.concatenate(on)
        output[split + "_off"] = np.concatenate(off)
        output[split + "_ids"] = np.asarray(data.perturbations[split])
        assert output[split + "_graph"].shape == output[split + "_off"].shape == (len(rows), 128)
        assert np.isfinite(output[split + "_graph"]).all() and np.isfinite(output[split + "_off"]).all()
    np.savez(str(folder / "graph_readout.npz"), **output)
if __name__=="__main__": replay()
"""
compile(source, "graph_readout.py", "exec")
Path("arm/graph_readout.py").write_text(source)
