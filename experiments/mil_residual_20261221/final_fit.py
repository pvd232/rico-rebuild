"""Matched ninth-epoch MIL experiment with a gradient-isolated control identity."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import mask_fit
from .step_init import check_prior
from .train import digest
from .trial.build import substitute

if TYPE_CHECKING:
    from rico.domain.mil.retrieval import PriorWeightedDonorRetrieval

ARMS = (
    "base",
    "refresh",
    "fixed",
    "slow",
    "residual",
    "frozen",
    "control",
    "control_residual",
)
FROZEN = ("frozen", "control", "control_residual")
DYNAMIC = ("refresh", "fixed", "slow")
CORRECTION = ("residual", "control_residual")
CONTROL_SHA = "8d5750f917663c79eda615d53cead8605c546caea128dbb26cbde040a966c653"


def fractions(path: Path) -> Tensor:
    """Only FIT control fractions enter the alternative initialization."""
    assert digest(path) == CONTROL_SHA
    y = torch.tensor(np.load(path), device="cuda")
    assert y.shape == (1703, 64) and (y >= 0).all()
    torch.testing.assert_close(y.sum(1), y.new_ones(1703), rtol=0, atol=2e-5)
    return y


def attach(
    model: PriorWeightedDonorRetrieval,
    target: Tensor,
    path: str,
    arm: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Use the direct head throughout. Control identity is a fixed covariate."""
    assert arm in ARMS
    mask_fit.attach(model, target, path, "direct", optimizer)
    if arm in FROZEN:
        cast(nn.Parameter, model.step_weight).requires_grad_(False)
    if arm in DYNAMIC:
        model.__dict__["dynamic_proxy"] = True
    if arm in CORRECTION:
        model.register_parameter(
            "graph_residual",
            nn.Parameter(target.new_zeros((64, 128), dtype=torch.float32)),
        )
        if optimizer is not None:
            optimizer.add_param_group(
                dict(params=[model.graph_residual], multiplier=1.0, weight_decay=0.0)
            )
    if arm == "slow" and optimizer is not None:
        graph = {
            id(p)
            for name, p in model.core.named_parameters()
            if not name.startswith("student.")
        }
        new = []
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if id(p) in graph]
            if not params:
                continue
            group["params"] = [p for p in group["params"] if id(p) not in graph]
            new.append(
                dict(group, params=params, multiplier=0.25 * group["multiplier"])
            )
        assert new
        for group in new:
            optimizer.add_param_group(group)


def tilt(
    model: PriorWeightedDonorRetrieval, graph: Tensor, keys: Tensor, weights: Tensor
) -> Tensor:
    """Predict a bounded donor log-weight correction from the graph alone.

    Multiplicative reweighting preserves excluded donors. Zero projection
    recovers the original distribution. Only the off-basis branch sees it.
    """
    score = (
        F.layer_norm(graph, (64,)) @ cast(Tensor, model.graph_residual)
    ) @ F.normalize(keys.detach(), dim=1).T
    changed = weights * score.tanh().exp()
    return changed / changed.sum(1, keepdim=True)


def prepare(arm: str, folder: Path, source: Path) -> dict[str, str]:
    """Build one isolated library. Keep the learning-rate horizon at 32 epochs."""
    hashes = mask_fit.prepare("direct", folder, source)
    lib = folder / "lib"
    mil = lib / "rico/domain/mil"
    t, i, g = [mil / (k + ".py") for k in ("training", "inference", "graph_encoder")]
    runner = lib / "tune_mil.py"
    substitute(
        runner,
        '        x,w = initialize(files["priors"], state["family_target"])',
        """        if os.environ["MIL_ARM"].startswith("control"):
            from arm.final_fit import fractions
            state["family_target"]=fractions(files["fractions"])
        x,w = initialize(files["priors"], state["family_target"])""",
    )
    substitute(t, "from arm.mask_fit import attach", "from arm.final_fit import attach")
    substitute(t, "        if value > best:", "        if epoch == 9:")
    substitute(
        t,
        "        if termination:\n            break",
        """        termination = "matched_epoch" if epoch==9 else None
        if termination:
            break""",
    )
    substitute(
        t,
        'selection=dict(metric="pearson_delta", split="tune", value=best)',
        'selection=dict(metric="pearson_delta", split="tune", value=best, rule="fixed_epoch_9")',
    )
    if arm in FROZEN:
        substitute(
            t,
            '            gradients={"encoder":model.step_weight.grad}',
            """            assert model.step_weight.grad is None
            gradients={}""",
        )
    if arm in ("fixed", "slow"):
        substitute(
            g,
            "        results = []",
            """        if similarity is not None:
            # Freeze the initial eligible order under this exact hidden mask.
            original=self.episode.similarity
            if hidden is not None:
                original=original.masked_fill(hidden[None],-torch.inf)
            ids=original.topk(17,dim=1).indices
            from types import SimpleNamespace
            top=SimpleNamespace(indices=ids,values=similarity.gather(1,ids))
        results = []""",
        )
    if arm in CORRECTION:
        substitute(
            g,
            "        return self.student.body[0](identity) + self.graph_input(torch.cat(results))",
            """        self.query_graph=torch.cat(results)
        return self.student.body[0](identity) + self.graph_input(self.query_graph)""",
        )
        substitute(
            t,
            '    full = model.query(features, env.context["graph"]["fit"])',
            """    query_graph=model.core.query_graph
    full = model.query(features, env.context["graph"]["fit"])""",
        )
        substitute(
            t,
            '    prediction = recover(prediction, weights, env.context["residual_bank"])',
            """    from arm.final_fit import tilt
    prediction = recover(prediction,tilt(model,query_graph,env.keys,weights),env.context["residual_bank"])""",
        )
        substitute(
            i,
            '                predictions.append(\n                    recover(base + env.shifts[split][ix], weights, env.context["residual_bank"])',
            """                from arm.final_fit import tilt
                weights=tilt(model,model.core.query_graph,env.keys,weights)
                predictions.append(
                    recover(base + env.shifts[split][ix], weights, env.context["residual_bank"])""",
        )
        substitute(
            t,
            "            for name,grad in gradients.items():",
            """            gradients["residual"]=model.graph_residual.grad
            for name,grad in gradients.items():""",
        )
    for p in (t, i, g, runner, Path(__file__), Path(mask_fit.__file__)):
        compile(p.read_text(), str(p), "exec")
        hashes[p.stem] = digest(p)
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int, choices=(123464, 123465, 123466))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    folder = args.output.resolve()
    parent = args.workspace.resolve()
    src = parent / "sensitivity/R1_100"
    cfg = json.loads(Path(__file__).with_name("mil_config.json").read_text())
    cfg["seed"] = args.seed
    inputs = {
        k: src / (k + ".pt") for k in ("response_data", "dependency", "cell_pool")
    }
    inputs.update(
        manifest=src / "manifest.json",
        tune_truth=parent / "M/tune_truth.npz",
        priors=Path("work/priors.npz").resolve(),
    )
    if args.arm.startswith("control"):
        inputs["fractions"] = Path("final/control_fit.npy").resolve()
    prior = check_prior(inputs["priors"])
    assert (
        prior
        == json.loads(inputs["manifest"].read_text())["source_sha256"]["priors.npz"]
    )
    if folder.exists():
        raise FileExistsError(folder)
    patches = prepare(args.arm, folder, parent / "sensitivity/lib")
    os.environ.update(MIL_ARM=args.arm, MIL_PRIORS=str(inputs["priors"]))
    spec = dict(
        arm=args.arm,
        seed=args.seed,
        config=cfg,
        files={k: str(v) for k, v in inputs.items()},
        patches=patches,
        driver=digest(Path(__file__)),
        manifest=digest(inputs["manifest"]),
        prior=prior,
    )
    (folder / "spec.json").write_text(json.dumps(spec, indent=2))
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    script = folder / "lib/fit_steps.py"
    script.write_text("""from pathlib import Path
import json
from tune_mil import train_mil, MILTrainConfig
folder=Path(__file__).resolve().parents[1]
spec=json.loads((folder/'spec.json').read_text())
paths={k:Path(v) for k,v in spec['files'].items()}
report=train_mil(paths,folder,MILTrainConfig.model_validate(spec['config']))
assert report['selection']['split']=='tune' and not report['HOLD_outcome_access']
""")
    subprocess.run([sys.executable, str(script)], cwd=script.parent, check=True)


if __name__ == "__main__":
    main()
