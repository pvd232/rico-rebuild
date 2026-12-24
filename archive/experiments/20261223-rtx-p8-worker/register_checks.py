"""Preserve the CPU graph construction and the two GPU prefix comparisons."""

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build


def prefix(raw: bytes) -> dict[str, float]:
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        files = {}
        for item in tar:
            stream = tar.extractfile(item)
            if stream is None:
                raise ValueError(item.name)
            files[item.name] = stream.read()
    ref, fast = sorted(
        (k for k in files if k.endswith("/steps.jsonl")),
        key=lambda k: "_ref_" not in k,
    )
    left = [json.loads(row) for row in files[ref].splitlines()]
    right = [json.loads(row) for row in files[fast].splitlines()][:14]
    if len(left) != 14:
        raise ValueError(ref)
    for a, b in zip(left, right, strict=True):
        for key in (
            "rows",
            "hidden",
            "rng",
            "rng_end",
            "total",
            "losses",
            "preclip",
            "noise",
        ):
            if a[key] != b[key]:
                raise ValueError(key)
    for key in ("updated", "gradient", "delta"):
        if left[0][key] != right[0][key]:
            raise ValueError(key)
    if (
        files[ref.replace("steps.jsonl", "epoch1.npz")]
        != files[fast.replace("steps.jsonl", "epoch1.npz")]
    ):
        raise ValueError("Epoch predictions differ")
    return {
        "speedup": sum(s["seconds"] for s in left) / sum(s["seconds"] for s in right)
    }


@build(config=BuildConfig)
def verify_checks(context: StageContext[BuildConfig]) -> None:
    payload = context.input_file("bundle").read_bytes()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        hashes = {
            k: hashlib.sha256(archive.read(k)).hexdigest() for k in archive.namelist()
        }
        graphs = json.loads(archive.read("validation.json"))
        if hashes["recovered.npz"] != graphs["baseline"]:
            raise ValueError("Baseline digest differs")
        for name, record in graphs["graphs"].items():
            if hashes[name + ".npz"] != record["sha256"]:
                raise ValueError(name)
        parity = {
            key: prefix(archive.read(key)) for key in ("parity8.tgz", "parity16.tgz")
        }
    context.outputs["evidence"].write_bytes(payload)
    context.outputs["summary"].write_text(
        json.dumps(
            {
                "scope": "External CPU graph build and RTX first-epoch comparisons",
                "sha256": hashes,
                "parity": parity,
            }
        )
    )


def main() -> None:
    path = Path("inputs/graph_and_prefix.zip")
    folder = Path("../../process-graph-v2")
    with zipfile.ZipFile(path, "w") as archive:
        for f in sorted(folder.iterdir()):
            if f.suffix in (".py", ".npz", ".json", ".jsonl"):
                archive.writestr(zipfile.ZipInfo(f.name), f.read_bytes())
        for name in (
            "parity8.tgz",
            "parity16.tgz",
            "fast.py",
            "verify_prefix.py",
            "run.sh",
        ):
            archive.writestr(zipfile.ZipInfo(name), (Path("..") / name).read_bytes())
    job = stage(
        verify_checks,
        stage_id="rico_graph_and_rtx_checks",
        inputs=(input("bundle", path=str(path), data_role=DataRole.BENCHMARK),),
        outputs={
            k: output(relative_path=f, data_role=DataRole.BENCHMARK)
            for k, f in (("summary", "summary.json"), ("evidence", "checks.zip"))
        },
        file_access="declared",
    )
    result = execution.run(
        plan(stage=job, seed=1223, output="summary", framework="numpy")
    )
    print(api.verify_run(run=result.path).run_id, result.status)


if __name__ == "__main__":
    main()
