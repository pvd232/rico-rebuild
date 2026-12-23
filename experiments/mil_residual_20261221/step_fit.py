"""Prepare and train one isolated run of the two-step MIL comparison."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .step_init import ARMS, check_prior
from .train import digest
from .trial.build import build, substitute


def prepare(arm: str, folder: Path, source: Path) -> dict[str, str]:
    """Use a private library so parallel fits cannot change each other's code."""
    patches = build("joint", folder, source)
    lib = folder / "lib"
    runner = lib / "tune_mil.py"
    substitute(
        runner,
        "        pool = ResidentCellPool(",
        """        import os
        from arm.step_init import SPLITS, initialize, normalize
        from rico.domain.mil.serialization import seed_all
        seed_all(config.seed)
        assert torch.equal(torch.cat([data.split_rows[k] for k in SPLITS]),torch.arange(2057,device="cuda"))
        x,w = initialize(files["priors"], state["family_target"])
        state["family"]=state["student_family"]=state["proxy_family"]=normalize(x@w)
        data.identity[:, :64]=state["family"]
        if os.environ["MIL_ARM"]=="clean":
            for key in ("control_model","control_family","control"):
                state.pop(key,None)
            data.gene_mse_scale=data.response_deltas.square().mean().clamp_min(1e-12).reciprocal()
        del x,w
        pool = ResidentCellPool(""",
    )
    if arm != "frozen":
        from .step_patch import patch

        patches.update(patch(arm, lib))
    for key, path in (
        ("tune_mil", runner),
        ("step_init", Path(__file__).with_name("step_init.py")),
    ):
        compile(path.read_text(), str(path), "exec")
        patches[key] = digest(path)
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
