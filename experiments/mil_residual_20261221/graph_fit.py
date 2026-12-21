"""Prepare a private copy of MIL for each graph and identity contrast."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .train import digest
from .trial.build import build, substitute

ARMS = ("rc", "cr", "complement", "graph", "rank8")


def prepare(folder: Path, parent: Path) -> dict[str, str]:
    patches = build("joint", folder, parent / "sensitivity/lib")
    lib = folder / "lib"
    root = lib / "rico/domain/mil"
    runner = lib / "tune_mil.py"
    substitute(
        runner,
        "        pool = ResidentCellPool(",
        """        import os
        from arm.graph_layers import intervene
        update = torch.load(files["control"],map_location="cuda",weights_only=True)
        assert update.pop("manifest")==file_sha256(files["manifest"])
        assert torch.equal(torch.cat([data.split_rows[k] for k in ("fit","tune","hold")]),torch.arange(2057,device="cuda"))
        intervene(os.environ["MIL_ARM"],data,state,update)
        pool = ResidentCellPool(""",
    )
    g = root / "graph_encoder.py"
    t = root / "training.py"
    i = root / "inference.py"
    for path in (g, t, i):
        substitute(
            path,
            "import torch\n",
            "import torch\nimport os\nfrom arm import graph_layers as intervention\n",
        )
    substitute(
        g, "layer.regulatory_share_logit.sigmoid()", "intervention.share(layer,target)"
    )
    substitute(
        t,
        "    optimizer, gain_optimizer = optimizers(model)",
        """    optimizer, gain_optimizer = optimizers(model)
    intervention.attach(model,os.environ["MIL_ARM"],recipe.seed,os.environ["MIL_PRIORS"],optimizer)""",
    )
    substitute(
        t,
        'features, fit = env.context["student_features"]["fit"], env.fit',
        'features, fit = intervention.features(model,env,"fit"), env.fit',
    )
    substitute(
        t,
        "        total.backward()",
        """        if hasattr(model,"left"):
            penalty=0.01*intervention.delta(model,"fit").square().mean()
            total=total+penalty
            parts={**parts,"rank_penalty":penalty}
        total.backward()""",
    )
    substitute(
        i,
        'identity = env.context["student_features"][split][ix]',
        "identity = intervention.features(model,env,split)[ix]",
    )
    substitute(
        i,
        '                    env.context["student_features"]["fit"],',
        '                    intervention.features(model,env,"fit"),',
    )
    # Gene nodes use the affine context path. The preceding relation-share
    # calculation only reaches the region output and had zero learned effect.
    context = root / "context.py"
    substitute(
        context,
        "    available = present[:, 8:].any(1, keepdim=True)",
        """    available = present[:, 8:].any(1, keepdim=True)
    if hasattr(layer, "node_share"):
        # Scale both affine terms without changing the established base.
        logit = F.layer_norm(target, (64,)) @ layer.node_share
        direction = direction * (1 + logit.tanh() * present[:, :8].any(1, keepdim=True))""",
    )
    for file in (runner, g, t, i, context, Path(__file__).with_name("graph_layers.py")):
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
    source = parent / "sensitivity/R1_100"
    control = Path("control.pt").resolve()
    cfg = json.loads(Path(__file__).with_name("mil_config.json").read_text())
    cfg["seed"] = args.seed
    inputs = {
        key: source / (key + ".pt")
        for key in ("response_data", "dependency", "cell_pool")
    }
    inputs.update(
        manifest=source / "manifest.json",
        tune_truth=parent / "M/tune_truth.npz",
        control=control,
    )
    if folder.exists():
        raise FileExistsError(folder)
    inputs["priors"] = Path("work/priors.npz").resolve()
    assert (
        digest(inputs["priors"])
        == json.loads(inputs["manifest"].read_text())["source_sha256"]["priors.npz"]
    )
    patches = prepare(folder, parent)
    runner = folder / "lib/tune_mil.py"
    os.environ.update(MIL_ARM=args.arm, MIL_PRIORS=str(inputs["priors"]))
    spec = dict(
        arm=args.arm,
        seed=args.seed,
        config=cfg,
        files={k: str(v) for k, v in inputs.items()},
        patches=patches,
        driver=digest(runner),
        manifest=digest(inputs["manifest"]),
        control=digest(control),
    )
    (folder / "spec.json").write_text(json.dumps(spec, indent=2))
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    script = folder / "lib/fit_control.py"
    script.write_text("""from pathlib import Path
import json
from tune_mil import train_mil, MILTrainConfig
folder = Path(__file__).resolve().parents[1]
spec = json.loads((folder/'spec.json').read_text())
paths = {k:Path(v) for k,v in spec['files'].items()}
report = train_mil(paths,folder,MILTrainConfig.model_validate(spec['config']))
assert report['selection']['split']=='tune' and not report['HOLD_outcome_access']
""")
    subprocess.run([sys.executable, str(script)], cwd=runner.parent, check=True)


if __name__ == "__main__":
    main()
