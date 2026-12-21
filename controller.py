"""Execute a sealed Spot submission and retain independent evaluation evidence."""

import hashlib
import io
import json
import re
import subprocess
import sys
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

SOURCE = (
    "joint.py",
    "build.py",
    "dispatch.sh",
    "run.sh",
    "setup.sh",
    "design.json",
    "apply.py",
)
DISPATCH = "joint_spot_1221"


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
        "joint.py",
        "build.py",
        "dispatch.sh",
        "run.sh",
        "setup.sh",
        "design.json",
        "apply.py",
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
    json.loads((root / "design.json").read_bytes())
    guard = root / "controller" / "submission.lock"
    with guard.open("x") as out:
        out.write(contract["sha256"])
    call = subprocess.run(
        ["/bin/bash", "dispatch.sh"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
        check=False,
    )
    (guard.parent / "dispatch.log").write_bytes(call.stdout)
    if call.returncode or call.stdout.splitlines().count(b"JOINT_SENT") != 1:
        raise ValueError(call.stdout.decode(errors="replace")[-2000:])
    context.outputs["launch"].write_bytes(call.stdout)
    context.outputs["artifact"].write_bytes(archive)
    context.outputs["evidence"].write_bytes(raw)


@build(config=BuildConfig)
def preserve(context: StageContext[BuildConfig]) -> None:
    """Keep the ordered source and score archive with the per-file digests."""
    raw = context.input_file("contract").read_bytes()
    archive = context.input_file("source").read_bytes()
    if hashlib.sha256(archive).hexdigest() != json.loads(raw)["sha256"]:
        raise ValueError("Evidence digest mismatch")
    context.outputs["artifact"].write_bytes(archive)
    context.outputs["evidence"].write_bytes(raw)


def main() -> None:
    key = sys.argv[1]
    if not re.fullmatch("[a-z][a-z0-9_]{1,54}", key):
        raise ValueError(key)
    root = Path.cwd().parents[1]
    launch = key == DISPATCH
    role = DataRole.TRAIN if launch else DataRole.BENCHMARK
    paths = list(SOURCE) if launch else sys.argv[2:]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected unique input files")
    if launch and (root / "controller/submission.lock").exists():
        raise FileExistsError(
            "Check controller/dispatch.log and worker before any retry"
        )
    package, receipt, sha = archive_inputs(key, root, paths)
    outputs = {"artifact": package.name, "evidence": receipt.name}
    if launch:
        outputs["launch"] = "submitted.txt"
    spec = stage(
        submit if launch else preserve,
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
    if launch:
        print((root / "controller/dispatch.log").read_text(), flush=True)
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
