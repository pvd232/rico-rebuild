"""Train one Family64 arm using the prepared RICO inputs and the saved teacher.

Launch from the repository root. The workspace must contain sensitivity/lib,
sensitivity/R1_100, M/tune_truth.npz and the original seeded model folders.
Each invocation uses a fresh output directory. No HOLD outcome is needed.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .trial.build import build


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(workspace: Path, output: Path, arm: str, seed: int) -> Path:
    """Attach the saved 25-epoch teacher, preserving its subsequent updates."""
    original = workspace / (
        "sensitivity/mil/R1_100" if seed == 123464 else f"mil_final/fits/R10_{seed}"
    )
    source = workspace / "sensitivity/R1_100"
    teacher = original / "teacher.pt"
    # The first seed used the shared configuration. The later two stored
    # identical copies with only the seed changed.
    cfg = json.loads(Path(__file__).with_name("mil_config.json").read_text())
    cfg["seed"] = seed
    refs = json.loads(Path(__file__).with_name("refs.json").read_text())
    if digest(original / "model.pt") != refs[str(seed)]["family"]["model"]:
        raise ValueError("Family64 checkpoint differs from the paired reference")
    if (original / "config.json").exists() and json.loads(
        (original / "config.json").read_text()
    ) != cfg:
        raise ValueError("MIL configuration differs from the paired reference")
    if cfg["seed"] != seed or cfg["teacher_initial_epochs"] != 25:
        raise ValueError("Teacher recipe differs from the reference")
    if output.exists():
        raise FileExistsError(output)
    hashes = build(arm, output, workspace / "sensitivity/lib")
    runner = output / "lib/tune_mil.py"
    text = runner.read_text()
    begin = text.index("def train_mil(")
    end = text.index(
        '    return json.loads((output / "training.json").read_text())', begin
    )
    body = text[begin:end]
    old = "        teacher = initialize_teacher(data, state, pool, recipe)"
    if body.count(old) != 1:
        raise ValueError("Teacher initialization source changed")
    body = body.replace(
        old,
        """        teacher = torch.load(files["teacher"], map_location="cpu", weights_only=True)
        teacher["keys"] = teacher["keys"].cuda()""",
    )
    runner.write_text(text[:begin] + body + text[end:])
    inputs = {
        k: source / (k + ".pt") for k in ("response_data", "cell_pool", "dependency")
    }
    inputs.update(
        manifest=source / "manifest.json",
        tune_truth=workspace / "M/tune_truth.npz",
        teacher=teacher,
    )
    record = dict(
        arm=arm,
        seed=seed,
        files={k: str(p) for k, p in inputs.items()},
        teacher_sha256=digest(teacher),
        reference_sha256=digest(original / "model.pt"),
        manifest_sha256=digest(inputs["manifest"]),
        patches=hashes,
        driver=digest(runner),
        config=cfg,
    )
    (output / "spec.json").write_text(json.dumps(record, indent=2))
    return runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("selection", "joint"))
    parser.add_argument("seed", type=int, choices=(123464, 123465, 123466))
    args = parser.parse_args()
    folder = args.output.resolve()
    runner = prepare(args.workspace.resolve(), folder, args.arm, args.seed)
    # Start the private library in a fresh interpreter so an imported RICO module
    # from a different experiment cannot supply the decoder or training loop.
    script = folder / "lib/fit_arm.py"
    script.write_text("""from pathlib import Path
import json
from tune_mil import MILTrainConfig,train_mil
root=Path(__file__).resolve().parents[1]
spec=json.loads((root/"spec.json").read_text())
cfg=MILTrainConfig.model_validate(spec["config"])
paths={k:Path(v) for k,v in spec["files"].items()}
(root/"config.json").write_text(json.dumps(spec["config"],indent=2))
report=train_mil(paths,root,cfg)
assert not report["HOLD_outcome_access"] and report["selection"]["split"]=="tune"
report.update(fresh_teacher=False, restored_teacher_sha256=spec["teacher_sha256"])
(root/"training.json").write_text(json.dumps(report,indent=2))
""")
    subprocess.run([sys.executable, str(script)], cwd=runner.parent, check=True)


if __name__ == "__main__":
    main()
