"""Train a fresh cell teacher and MIL student with Control64.

The prepared dataset contains the original identity and response bank. Replace
the identity before constructing the teacher or compiling proxy neighbors.
The response observations and global-control evaluation target stay fixed.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .train import digest
from .trial.build import build, substitute


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int, choices=(123464, 123465, 123466))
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
    patches = build("joint", folder, parent / "sensitivity/lib")
    runner = folder / "lib/tune_mil.py"
    # Keep the original teacher initialization, optimizer and alternating schedule.
    substitute(
        runner,
        "        pool = ResidentCellPool(",
        """        update = torch.load(files["control"], map_location="cuda", weights_only=True)
        assert update.pop("manifest") == file_sha256(files["manifest"])
        assert update.pop("perturbations") == data.perturbations
        assert set(update) == {"family", "student_family", "proxy_family", "control_family",
                               "control", "control_model", "family_target"}
        state.update(update)
        data.identity[:, :64] = state["family"]
        pool = ResidentCellPool(""",
    )
    spec = dict(
        arm="control",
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
