"""Submit the four-by-three MIL matrix and retain verified evidence as VIPER artifacts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build


def load(value: Readable) -> bytes:
    with value.open() as f:
        return f.read()


@build(config=BuildConfig)
def submit(context: StageContext[BuildConfig]) -> None:
    """Dispatch only the machines and program pinned by the frozen contract."""
    contract = json.loads(context.input_file("contract").read_bytes())
    root = Path(contract["root"])
    for file, digest in contract["files"].items():
        if hashlib.sha256((root / file).read_bytes()).hexdigest() != digest:
            raise ValueError(file)
    result = subprocess.run(
        [sys.executable, "-Bu", "fire.py", "code", "all"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    if result.stdout.count(b"sent") != 12:
        raise ValueError(result.stdout.decode())
    context.outputs["launch"].write_bytes(result.stdout)
    context.outputs["source"].write_bytes(context.input_file("package").read_bytes())
    context.outputs["plan"].write_bytes(context.input_file("contract").read_bytes())


@build(config=BuildConfig)
def preserve(context: StageContext[BuildConfig]) -> None:
    """Persist a verified remote experiment bundle and its content digest."""
    payload = context.input_file("payload").read_bytes()
    receipt = context.input_file("receipt").read_bytes()
    if hashlib.sha256(payload).hexdigest() != json.loads(receipt)["sha256"]:
        raise ValueError("payload")
    context.outputs["artifact"].write_bytes(payload)
    context.outputs["evidence"].write_bytes(receipt)


def main() -> None:
    key = sys.argv[1]
    role = (
        DataRole.BENCHMARK
        if key.startswith("scores")
        else (DataRole.TRAIN if key == "dispatch" else DataRole.TUNE)
    )
    if key == "dispatch":
        task = submit
        inputs = {"contract": "worker.json", "package": "package.tar"}
        names = {
            "launch": "submitted.txt",
            "source": "package.tar",
            "plan": "contract.json",
        }
    else:
        task = preserve
        inputs = {"payload": key + ".tar", "receipt": key + ".json"}
        names = {"artifact": key + ".tar", "evidence": key + ".json"}
    spec = stage(
        task,
        stage_id=key,
        inputs=tuple(
            input(k, path="inputs/" + v, data_role=role) for k, v in inputs.items()
        ),
        outputs={
            k: output(relative_path=v, loader=load, data_role=role)
            for k, v in names.items()
        },
    )
    result = execution.run(
        plan(
            stage=spec,
            seed=int(key[-6:]) if key[-6:].isdigit() else 1221,
            output=next(iter(names)),
            framework="numpy",
        ),
        timeout_seconds=900,
    )
    print(result.status, result.path, flush=True)
    print(api.verify_run(run=result.path).run_id, flush=True)


if __name__ == "__main__":
    main()
