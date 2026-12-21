"""Score nine paired RTX models using verified fits. Held-out labels stay local."""

import csv
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

KEY = "benchmark_joint_1221"
ARMS = ("zero", "response", "joint")
SEEDS = (123464, 123465, 123466)
FILES = ("complete", "metrics.tar", "train.log")
REFS = {
    "string112-1221-2106/refs/hold.npz": "574cda0b0d8f38dd2d47135819a3623ab3239ce3457e309b104e5937ab530ff8",
    "string112-1221-2106/refs/tune.npz": "f30203e556c7fef4f01e24d6635870518f25777e0488d6b72e9d286c7d1b125d",
    "string112-1221-2106/source.npz": "2defcd1ce3869f98a02d62807be205a8f70d4418257c39e71e60f6fed517476d",
    "stringmask-1221-2206/availability.npz": "ff6c1db3f024c9b7b5b0455f46ad739b3f36781090688a9f796d2a37b6d92ea9",
}
Record = dict[str, Any]


def load(value: Readable) -> bytes:
    """Keep the artifact loader free of workspace imports."""
    with value.open() as stream:
        return stream.read()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verify_fit(folder: Path) -> None:
    records = [
        r.split(maxsplit=1)
        for r in (folder / "complete").read_text().splitlines()
        if r.strip()
    ]
    by_name = {k.removeprefix("./"): v for v, k in records}
    if len(by_name) != len(records):
        raise ValueError("Duplicate receipt member")
    for name in ("metrics.tar", "train.log"):
        if digest((folder / name).read_bytes()) != by_name[name]:
            raise ValueError(f"Invalid receipt for {folder.name}/{name}")


def verified_unpack(root: Path, payload: bytes, manifest: Record) -> None:
    if digest(payload) != manifest["archive"]:
        raise ValueError("Fit archive digest mismatch")
    expected = sorted(
        f"results/{a}_{s}/{f}" for a in ARMS for s in SEEDS for f in FILES
    )
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        if (
            sorted(archive.getnames()) != expected
            or sorted(manifest["files"]) != expected
        ):
            raise ValueError("Expected three arms, three seeds and three files per fit")
        for name in expected:
            stream = archive.extractfile(name)
            if stream is None or not archive.getmember(name).isfile():
                raise ValueError(name)
            data = stream.read()
            if digest(data) != manifest["files"][name]:
                raise ValueError(name)
            (root / name).parent.mkdir(exist_ok=True, parents=True)
            (root / name).write_bytes(data)
    for seed in SEEDS:
        for arm in ARMS:
            verify_fit(root / f"results/{arm}_{seed}")


def local_references(folder: Path, manifest: Record) -> None:
    if manifest["references"] != REFS:
        raise ValueError("Unrecognized scoring references")
    for name, sha in REFS.items():
        origin = Path(manifest["reference_root"]) / name
        if digest(origin.read_bytes()) != sha:
            raise ValueError(name)
        (folder / name).parent.mkdir(exist_ok=True, parents=True)
        (folder / name).symlink_to(origin)


def check_table(raw: bytes) -> None:
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    keys = {(r["split"], int(r["seed"]), r["gene"]) for r in rows}
    if len(keys) != len(rows) or len(rows) != 1062:
        raise ValueError("Expected 1,062 unique paired query rows")
    for split, n in (("tune", 82), ("hold", 272)):
        sets = [
            {g for label, s, g in keys if label == split and s == seed}
            for seed in SEEDS
        ]
        if len(sets[0]) != n or sets[0] != sets[1] or sets[1] != sets[2]:
            raise ValueError(f"Unpaired {split} genes")


def check_summary(report: Record, manifest: Record) -> None:
    """Bind the scored full sample and primary contrast back to the sealed files."""
    used = report["provenance"]
    expected = {
        "scorer": manifest["scorer"],
        "targets": {
            s: REFS[f"string112-1221-2106/refs/{s}.npz"] for s in ("tune", "hold")
        },
        "source": REFS["string112-1221-2106/source.npz"],
        "availability": REFS["stringmask-1221-2206/availability.npz"],
        "first_only": False,
        "seeds": list(SEEDS),
    }
    for key, value in expected.items():
        if used[key] != value:
            raise ValueError(f"Wrong scoring provenance for {key}")
    if (
        report["primary"]["population"] != "hold_covered"
        or report["primary"]["contrast"] != "joint_minus_response"
    ):
        raise ValueError("Wrong primary contrast")
    if (
        report["hold_covered"]["n"] != 267
        or report["primary"]["result"] != report["hold_covered"]["joint_minus_response"]
    ):
        raise ValueError("Wrong primary population or result")
    for seed in SEEDS:
        for arm in ARMS:
            fit = f"{arm}_{seed}"
            for name, key in (("metrics.tar", "metrics"), ("train.log", "train_log")):
                if used["fits"][fit][key] != manifest["files"][f"results/{fit}/{name}"]:
                    raise ValueError(f"Wrong scoring file {fit}/{name}")


@build(config=BuildConfig)
def paired_benchmark(context: StageContext[BuildConfig]) -> None:
    """Run the reviewed score program on authenticated archives and local labels."""
    raw = context.input_file("manifest").read_bytes()
    manifest = json.loads(raw)
    source = context.input_file("scorer").read_bytes()
    if digest(source) != manifest["scorer"]:
        raise ValueError("Scorer mismatch")
    with tempfile.TemporaryDirectory(prefix="joint-viper-") as folder:
        tmp = Path(folder)
        root = tmp / "node-reconstruction-1221"
        verified_unpack(root, context.input_file("fits").read_bytes(), manifest)
        local_references(tmp, manifest)
        (tmp / "score.py").write_bytes(source)
        subprocess.run(
            [sys.executable, "-IB", "score.py", str(root)], cwd=tmp, check=True
        )
        summary = (tmp / "summary.json").read_bytes()
        paired = (tmp / "paired.csv").read_bytes()
        check_table(paired)
        check_summary(json.loads(summary), manifest)
        context.outputs["summary"].write_bytes(summary)
        context.outputs["paired"].write_bytes(paired)
        context.outputs["provenance"].write_bytes(raw)


def publication(study: Path, receipt: Record) -> Record:
    folder = study / ".viper/publications" / receipt["operation"]
    op = json.loads((folder / "operation.json").read_bytes())
    if (
        op["id"] != receipt["operation"]
        or op["status"] != "succeeded"
        or not op["published"]
    ):
        raise ValueError("Unpublished dispatch")
    if op["targets"][0]["destination"]["workspace"] != "bami_milfactor_1221_1633":
        raise ValueError("Wrong publication workspace")
    if len(op["jobs"]) != receipt["proofs"] or not op["jobs"]:
        raise ValueError("Incomplete publication proof set")
    for job in op["jobs"]:
        if not any((folder / "proofs" / job).glob("*.json")):
            raise ValueError(job)
    path = receipt["resolved"]
    if Path(path).parent.name != receipt["run"] or Path(path).name != "resolved.yaml":
        raise ValueError("Wrong run identity")
    sha = digest((study / path).read_bytes())
    if sha != receipt["sha256"] or op["terminals"][path]["sha256"] != sha:
        raise ValueError("Wrong terminal run record")
    return op


def dispatch_record(root: Path) -> Record:
    from controller import DISPATCH, SOURCE

    folder = root / "controller"
    study = folder / "study"
    receipt = json.loads((folder / (DISPATCH + ".receipt")).read_bytes())
    op = publication(study, receipt)
    expected = receipt["archive"]
    if (folder / "submission.lock").read_text() != expected:
        raise ValueError("Dispatch lock mismatch")
    archive = study / "inputs" / (DISPATCH + ".tar")
    if digest(archive.read_bytes()) != expected:
        raise ValueError("Wrong training driver archive")
    refs = {r["stored_at"]["path"]: r["sha256"] for r in op["refs"]}
    base = Path(receipt["resolved"]).parent / "artifacts" / DISPATCH
    if refs[str(base / "artifact" / archive.name)] != expected:
        raise ValueError("Published driver differs from dispatched driver")
    log = (folder / "dispatch.log").read_bytes()
    if (
        refs[str(base / "launch/submitted.txt")] != digest(log)
        or log.splitlines().count(b"JOINT_SENT") != 1
    ):
        raise ValueError("Dispatch confirmation mismatch")
    with tarfile.open(archive) as handles:
        if handles.getnames() != list(SOURCE):
            raise ValueError("Wrong dispatch sources")
        design = handles.extractfile("design.json")
        if design is None:
            raise ValueError("Missing protocol")
        protocol = json.loads(design.read())
    if (
        set(protocol["arms"]) != set(ARMS)
        or tuple(protocol["seeds"]) != SEEDS
        or protocol["epoch"] != 16
    ):
        raise ValueError("Wrong arms, seeds or epoch")
    return dict(receipt=receipt, protocol=protocol)


def seal(root: Path) -> str:
    dispatch = dispatch_record(root)
    scorer = (root / "score.py").read_bytes()
    if scorer != Path("joint_score.py").read_bytes():
        raise ValueError("Scorer differs from the committed version")
    Path("inputs/score.py").write_bytes(scorer)
    files: dict[str, str] = {}
    bundle = Path("inputs/fits.tar")
    with tarfile.open(bundle, "w") as archive:
        for seed in SEEDS:
            for arm in ARMS:
                verify_fit(root / f"results/{arm}_{seed}")
                for item in FILES:
                    name = f"results/{arm}_{seed}/{item}"
                    data = (root / name).read_bytes()
                    files[name] = digest(data)
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
    with bundle.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(
        dispatch=dispatch,
        archive=sha,
        files=files,
        reference_root=str(root.parent),
        references=REFS,
        scorer=digest(scorer),
    )
    Path("inputs/benchmark.json").write_text(json.dumps(manifest, indent=2))
    return sha


def main() -> None:
    from controller import verify_publication

    root = Path.cwd().parents[1]
    sha = seal(root)
    role = DataRole.BENCHMARK
    names = {
        "summary": "summary.json",
        "paired": "paired.csv",
        "provenance": "benchmark.json",
    }
    spec = stage(
        paired_benchmark,
        stage_id=KEY,
        inputs=(
            input("manifest", path="inputs/benchmark.json", data_role=role),
            input("fits", path="inputs/fits.tar", data_role=role),
            input("scorer", path="inputs/score.py", data_role=role),
        ),
        outputs={
            k: output(relative_path=v, loader=load, data_role=role)
            for k, v in names.items()
        },
    )
    result = execution.run(
        plan(stage=spec, seed=1221, output="summary", framework="numpy"),
        timeout_seconds=900,
    )
    run = api.verify_run(run=result.path).run_id
    print(result.status, result.path, run, flush=True)
    if result.status != "succeeded":
        raise ValueError(result.status)
    (root / "eval").mkdir(exist_ok=True)
    for key, filename in names.items():
        data = result.outputs[key].read_bytes()
        (root / "eval" / filename).write_bytes(data)
        print(filename, digest(data), flush=True)
    verify_publication(KEY, run, sha)


if __name__ == "__main__":
    main()
