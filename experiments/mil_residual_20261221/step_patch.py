"""Checked changes to a run's private copy of the MIL trainer and predictor."""

from pathlib import Path

from .train import digest
from .trial.build import substitute


def patch(arm: str, lib: Path) -> dict[str, str]:
    mil = lib / "rico/domain/mil"
    t, i, g, m = [
        mil / (k + ".py") for k in ("training", "inference", "graph_encoder", "model")
    ]
    files = [t, i, Path(__file__).with_name("step_layers.py")]
    for path in (t, i):
        substitute(
            path,
            "import torch\n",
            "import torch\nimport os\nfrom arm import step_layers as steps\n",
        )
    substitute(
        t,
        "    optimizer, gain_optimizer = optimizers(model)",
        """    optimizer, gain_optimizer = optimizers(model)
    steps.attach(model,state["family_target"],os.environ["MIL_PRIORS"],os.environ["MIL_ARM"],optimizer)""",
    )
    substitute(
        t,
        'features, fit = env.context["student_features"]["fit"], env.fit',
        'features, fit = steps.features(model,env,"fit"), env.fit',
    )
    substitute(
        i,
        'identity = env.context["student_features"][split][ix]',
        "identity = steps.features(model,env,split)[ix]",
    )
    substitute(
        i,
        '                    env.context["student_features"]["fit"],',
        '                    steps.features(model,env,"fit"),',
    )
    substitute(
        t,
        "        total.backward()",
        """        if hasattr(model,"step_target"):
            penalty=0.1*(steps.identity(model)[:1703]-model.step_target).square().mean()
            total=total+penalty
            parts={**parts,"identity":penalty}
        if hasattr(model,"step_head"):
            aux=0.1*(batch.full_queries@model.step_head-batch.reconstruction_target).square().mean()
            total=total+aux
            parts={**parts,"reconstruction":aux}
        total.backward()
        if batch_number==1 and epoch==2:
            gradients={"encoder":model.step_weight.grad}
            if hasattr(model.core,"step_similarity"):
                gradients["proxy"]=model.core.step_similarity.grad
            if hasattr(model,"step_head"):
                gradients["head"]=model.step_head.grad
            for name,grad in gradients.items():
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().max()>0,name
                print("STEP_GRAD",name,float(grad.norm()))""",
    )
    if arm in ("proxy", "clean"):
        files.append(g)
        substitute(
            g,
            "        results = []",
            """        from arm import step_layers as steps
        similarity=getattr(self,"step_similarity",None)
        hidden=graph.get("hidden")
        top=None if similarity is None else (similarity if hidden is None else similarity.masked_fill(hidden[None],-torch.inf)).topk(17,dim=1)
        results = []""",
        )
        substitute(
            g,
            "            capture = self.capture_remaining > 0",
            """            if top is not None:
                pack=steps.reweight(self.episode,pack,graph["roots"][start:start+chunk],hidden,top.values,top.indices)
            capture = self.capture_remaining > 0""",
        )
    if arm == "clean":
        objective = lib / "rico/loss/mil/objective.py"
        files.extend([m, objective])
        substitute(
            lib / "tune_mil.py",
            "        del x,w",
            """        state["control"]={"fit":state["family"][:1703,:0]}
        del x,w""",
        )
        substitute(
            m,
            """        chol = torch.linalg.cholesky(
            activity @ activity.T
            + 0.01 * len(activity) * torch.eye(len(activity), device=device)
        )
        u = activity.T @ torch.cholesky_solve(target, chol)""",
            """        from arm.step_init import descent
        u=descent(activity,target).to(activity.dtype)""",
        )
        substitute(
            objective,
            """    parts["reconstruction"] = 0.1 * fixed_target_varpro(
        batch.full_queries, batch.reconstruction_target
    )""",
            """    parts["reconstruction"]=batch.full_queries.sum()*0.""",
        )
    hashes = {}
    for path in files:
        compile(path.read_text(), str(path), "exec")
        hashes[path.stem] = digest(path)
    return hashes
