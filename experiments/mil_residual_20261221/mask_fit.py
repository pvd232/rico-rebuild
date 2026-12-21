"""Run the matched-scale MIL comparisons without changing the original study."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from . import step_fit, step_layers
from .step_init import FIT, check_prior
from .train import digest
from .trial.build import substitute

ARMS = ("unconditioned", "descent", "direct", "auxiliary", "masked")
HEAD = ("direct", "auxiliary")
SCALE = 12.667215347290039


def attach(
    model: nn.Module,
    target: Tensor,
    path: str,
    arm: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Use shared layers, changing the graph and auxiliary loss independently.

    Every excluded row starts at zero. Mask gradients before gradient clipping
    so those rows cannot affect the global norm or Adam optimizer moments.
    """
    assert arm in ARMS
    base = "clean" if arm in HEAD else "proxy" if arm == "masked" else "learned"
    step_layers.attach(model, target, path, base, optimizer)
    if arm in HEAD:
        del model.__dict__["dynamic_proxy"]
    if arm == "direct":
        delattr(model, "step_target")
    x = cast(Tensor, model.step_x)
    w = cast(nn.Parameter, model.step_weight)
    inactive = x[:FIT].abs().amax(0) == 0
    assert int(inactive.sum()) == 403 and not w[inactive].count_nonzero()
    model.register_buffer("inactive_rows", inactive, persistent=False)
    if optimizer is not None:

        def supported(gradient: Tensor) -> Tensor:
            return gradient.masked_fill(inactive[:, None], 0)

        w.register_hook(supported)


def prepare(arm: str, folder: Path, source: Path) -> dict[str, str]:
    """Generate an isolated training library, pinning the historical coefficient scale."""
    assert arm in ARMS
    base = "clean" if arm in HEAD else "proxy" if arm == "masked" else "learned"
    patches = step_fit.prepare(base, folder, source)
    lib = folder / "lib"
    mil = lib / "rico/domain/mil"
    t = mil / "training.py"
    runner = lib / "tune_mil.py"
    files = [runner, t, Path(__file__)]
    substitute(
        t, "    steps.attach(", "    from arm.mask_fit import attach\n    attach("
    )
    substitute(
        t,
        "        optimizer.step()\n        constrain(model)",
        """        optimizer.step()
        torch.ops.aten._assert_async.msg(model.step_weight[model.inactive_rows].count_nonzero()==0, "Excluded annotation moved")
        constrain(model)""",
    )
    substitute(
        runner,
        '        if os.environ["MIL_ARM"]=="clean":',
        f"""        data.gene_mse_scale=data.gene_mse_scale.new_tensor({SCALE})
        if os.environ["MIL_ARM"]!="masked":""",
    )
    substitute(
        runner,
        "            data.gene_mse_scale=data.response_deltas.square().mean().clamp_min(1e-12).reciprocal()",
        """            state["control"]={"fit":state["family"][:1703,:0]}"""
        if arm not in HEAD
        else '            assert "control_model" not in state',
    )
    if arm == "descent":
        m = mil / "model.py"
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
        files.append(m)
    for file in files:
        compile(file.read_text(), str(file), "exec")
        patches[file.stem] = digest(file)
    return patches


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
