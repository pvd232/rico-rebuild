"""Dispatch two frozen-checkpoint interventions through one sealed VIPER stage."""

import hashlib
import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

SOURCE = ("crossover.py", "cross_score.py", "cross.sh", "send_cross.sh", "cross.json")
DISPATCH = "cross_spot_1221"


def load(value: Readable) -> bytes:
    with value.open() as stream:
        return stream.read()


@build(config=BuildConfig)
def submit(context: StageContext[BuildConfig]) -> None:
    """Check archived and live source bytes before one permitted submission."""
    raw = context.input_file("contract").read_bytes()
    contract = json.loads(raw)
    archive = context.input_file("source").read_bytes()
    if hashlib.sha256(archive).hexdigest() != contract["sha256"]:
        raise ValueError("Source digest mismatch")
    root = Path(contract["root"])
    names = (
        "crossover.py",
        "cross_score.py",
        "cross.sh",
        "send_cross.sh",
        "cross.json",
    )
    if set(contract["files"]) != set(names):
        raise ValueError("Incomplete submission")
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        if bundle.getnames() != list(names):
            raise ValueError("Unexpected archive members")
        for name in names:
            item = bundle.extractfile(name)
            if item is None:
                raise ValueError(name)
            data = item.read()
            if (
                data != (root / name).read_bytes()
                or hashlib.sha256(data).hexdigest() != contract["files"][name]
            ):
                raise ValueError(name)
    json.loads((root / "cross.json").read_bytes())
    guard = root / "crossctl" / "submission.lock"
    with guard.open("x") as out:
        out.write(contract["sha256"])
    call = subprocess.run(
        ["/bin/bash", "send_cross.sh"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
        check=False,
    )
    (guard.parent / "dispatch.log").write_bytes(call.stdout)
    if call.returncode or call.stdout.splitlines().count(b"CROSS_SENT") != 1:
        raise ValueError(call.stdout.decode(errors="replace")[-2000:])
    context.outputs["launch"].write_bytes(call.stdout)
    context.outputs["artifact"].write_bytes(archive)
    context.outputs["evidence"].write_bytes(raw)


def main() -> None:
    key = DISPATCH
    root = Path.cwd().parents[1]
    if Path.cwd() != root / "crossctl" / "study":
        raise RuntimeError("Run from the dedicated crossctl workspace")
    if (root / "crossctl/submission.lock").exists():
        raise FileExistsError(
            "Check crossctl/dispatch.log and the worker before any retry"
        )
    if any((root / name).is_symlink() for name in SOURCE):
        raise ValueError("Replay sources must be local files")
    role = DataRole.BENCHMARK
    package, receipt, sha = archive_inputs(key, root, list(SOURCE))
    outputs = {
        "artifact": package.name,
        "evidence": receipt.name,
        "launch": "submitted.txt",
    }
    spec = stage(
        submit,
        stage_id=key,
        inputs=(
            input("source", path=str(package), data_role=role),
            input("contract", path=str(receipt), data_role=role),
        ),
        outputs={
            k: output(relative_path=v, loader=load, data_role=role)
            for k, v in outputs.items()
        },
    )
    result = execution.run(
        plan(stage=spec, seed=1221, output="artifact", framework="numpy"),
        timeout_seconds=900,
    )
    run = api.verify_run(run=result.path).run_id
    print(result.status, result.path, run, flush=True)
    if result.status != "succeeded":
        raise ValueError(result.status)
    print((root / "crossctl/dispatch.log").read_text(), flush=True)
    verify_publication(key, run, sha)


def archive_inputs(key: str, root: Path, paths: list[str]) -> tuple[Path, Path, str]:
    package = Path("inputs", key + ".tar")
    receipt = package.with_suffix(".json")
    digests: dict[str, str] = {}
    with tarfile.open(package, "w") as out:
        for name in paths:
            p = root / name
            if Path(name).is_absolute() or ".." in Path(name).parts or not p.is_file():
                raise ValueError(name)
            data = p.read_bytes()
            digests[name] = hashlib.sha256(data).hexdigest()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
    sha = hashlib.sha256(package.read_bytes()).hexdigest()
    receipt.write_text(
        json.dumps(dict(root=str(root), files=digests, sha256=sha), indent=2)
    )
    return package, receipt, sha


def verify_publication(key: str, run: str, sha: str) -> None:
    for _ in range(120):
        for path in Path(".viper/publications").glob("*/operation.json"):
            op = json.loads(path.read_text())
            if op["status"] != "succeeded" or not op["published"]:
                continue
            for ref, info in op["terminals"].items():
                if Path(ref).parent.name != run or Path(ref).name != "resolved.yaml":
                    continue
                if (
                    op["targets"][0]["destination"]["workspace"]
                    != "bami_milfactor_1221_1633"
                ):
                    raise ValueError("Wrong destination")
                if hashlib.sha256(Path(ref).read_bytes()).hexdigest() != info["sha256"]:
                    raise ValueError("Publication hash mismatch")
                if (
                    set(op["jobs"])
                    != {p.name for p in (path.parent / "proofs").glob("*")}
                    or not op["jobs"]
                ):
                    continue
                proof = dict(
                    run=run,
                    operation=op["id"],
                    proofs=len(op["jobs"]),
                    resolved=ref,
                    sha256=info["sha256"],
                    archive=sha,
                )
                Path("..", key + ".receipt").write_text(json.dumps(proof, indent=2))
                print("PUBLISHED", proof, flush=True)
                return
        time.sleep(5)
    raise TimeoutError(run)


if __name__ == "__main__":
    main()
