"""Score matched RTX runs with verified inputs. Keep raw labels on the Mac."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

KEY = "benchmark_fusion_1221"


def load(value: Readable) -> bytes:
    with value.open() as stream:
        return stream.read()


@build(config=BuildConfig)
def paired_benchmark(context: StageContext[BuildConfig]) -> None:
    """Evaluate exactly six sealed fits against the authenticated local references."""
    raw = context.input_file("manifest").read_bytes()
    manifest = json.loads(raw)
    payload = context.input_file("fits").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["archive"]:
        raise ValueError("Fit bundle digest mismatch")
    expected = {
        f"results/{arm}_{seed}/{file}"
        for arm in ("dual", "gate")
        for seed in (123464, 123465, 123466)
        for file in ("complete", "metrics.tar", "train.log")
    }
    source = context.input_file("scorer").read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest["scorer"]:
        raise ValueError("Scorer digest mismatch")
    with tempfile.TemporaryDirectory(prefix="rtx-viper-") as folder:
        tmp = Path(folder)
        root = tmp / "fusion"
        (tmp / "score.py").write_bytes(source)
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            if not (
                sorted(archive.getnames())
                == sorted(expected)
                == sorted(manifest["files"])
            ):
                raise ValueError("Unexpected files")
            for name, sha in manifest["files"].items():
                stream = archive.extractfile(name)
                if stream is None or not archive.getmember(name).isfile():
                    raise ValueError(name)
                data = stream.read()
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(name)
                (root / name).parent.mkdir(exist_ok=True, parents=True)
                (root / name).write_bytes(data)
        for path, sha in manifest["references"].items():
            origin = Path(manifest["reference_root"]) / path
            if hashlib.sha256(origin.read_bytes()).hexdigest() != sha:
                raise ValueError(path)
            (tmp / path).parent.mkdir(exist_ok=True, parents=True)
            (tmp / path).symlink_to(origin)
        subprocess.run(
            [sys.executable, "-IB", "score.py", str(root)], cwd=tmp, check=True
        )
        summary = (tmp / "summary.json").read_bytes()
        paired = (tmp / "paired.csv").read_bytes()
        report = json.loads(summary)
        if (
            report["provenance"]["scorer"] != manifest["scorer"]
            or len(paired.splitlines()) != 1063
        ):
            raise ValueError("Scoring output mismatch")
        context.outputs["summary"].write_bytes(summary)
        context.outputs["paired"].write_bytes(paired)
        context.outputs["provenance"].write_bytes(raw)


def seal(root: Path) -> str:
    """Bind the dispatch receipt, exact scorer, reference hashes and six result bundles."""
    from fusion_score import BASELINE, SOURCE, TARGETS

    dispatch = json.loads((root / "controller/fusion_spot_1221.receipt").read_bytes())
    record = root / "controller/study" / dispatch["resolved"]
    if hashlib.sha256(record.read_bytes()).hexdigest() != dispatch["sha256"]:
        raise ValueError("Dispatch record mismatch")
    if (root / "controller/submission.lock").read_text() != dispatch["archive"]:
        raise ValueError("Dispatch source mismatch")
    scorer = (root / "eval/score.py").read_bytes()
    if scorer != Path("fusion_score.py").read_bytes():
        raise ValueError("Scorer differs from committed source")
    (Path("inputs") / "score.py").write_bytes(scorer)
    files: dict[str, str] = {}
    bundle = Path("inputs/fits.tar")
    with tarfile.open(bundle, "w") as archive:
        for seed in (123464, 123465, 123466):
            for arm in ("dual", "gate"):
                for item in ("complete", "metrics.tar", "train.log"):
                    name = f"results/{arm}_{seed}/{item}"
                    data = (root / name).read_bytes()
                    files[name] = hashlib.sha256(data).hexdigest()
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    refs = {f"string112-1221-2106/refs/{k}.npz": v for k, v in TARGETS.items()}
    refs["string112-1221-2106/string_neighbors.csv"] = SOURCE
    refs["stringmask-1221-2206/per_gene.csv"] = BASELINE
    manifest = dict(
        dispatch=dispatch,
        archive=sha,
        files=files,
        reference_root=str(root.parent),
        references=refs,
        scorer=hashlib.sha256(scorer).hexdigest(),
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
    for key, filename in names.items():
        data = result.outputs[key].read_bytes()
        (root / "eval" / filename).write_bytes(data)
        print(filename, hashlib.sha256(data).hexdigest(), flush=True)
    verify_publication(KEY, run, sha)


if __name__ == "__main__":
    main()
