"""Native private-only execution of published TxPert GAT graph transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build
from viper.storage import workflow

from rico.commands.compute import GPU

FILES = {
    "publisher": (
        "publisher-source.tgz",
        "sha256",
        "b125867e5e15a30ea3d0420b077e8ec06c3e32a950f4c706cd32d4d2dbe2aa4b",
    ),
    "data": ("K562_single_cell_line.zip", "md5", "6be4c8239fd7e6b70d2ffe7b80c3c7bc"),
    "checkpoint": ("checkpoints.zip", "md5", "4058d19e14882a3bd2545b1512f1acde"),
    "projection": (
        "projection.json",
        "sha256",
        "275095c3e97cf77faf8436240c116b9038575bcbae5f49318bcd3ffca6c5337f",
    ),
}


def _extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            path = Path(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe publisher archive member")
        source.extractall(destination)


@build(config=BuildConfig)
def compare_graphs(context: StageContext[BuildConfig]) -> None:
    """Materialize only declared publisher files on the private GPU."""
    python = Path(os.environ["TXPERT_PYTHON"])
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Missing exact external publisher environment")
    with tempfile.TemporaryDirectory(prefix="txpert-private-") as temp:
        work = Path(temp)
        for key, (name, algorithm, digest) in FILES.items():
            path = work / name
            with context.input_file(key).open() as source, path.open("wb") as target:
                shutil.copyfileobj(source, target)
            with path.open("rb") as f:
                if hashlib.file_digest(f, algorithm).hexdigest() != digest:
                    raise ValueError("Publisher or projection source differs: " + key)
        with tarfile.open(work / FILES["publisher"][0]) as source:
            source.extractall(work, filter="data")
        publisher = work / "txpert"
        cache = publisher / "cache"
        cache.mkdir()
        _extract_zip(work / FILES["data"][0], cache)
        _extract_zip(work / FILES["checkpoint"][0], cache)
        evaluator = Path(__file__).with_name("txpert_evaluate.py")
        env = {
            **os.environ,
            "PYTHONPATH": str(evaluator.parent),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
        subprocess.run(
            [
                str(python),
                str(evaluator),
                "--publisher",
                str(publisher),
                "--projection",
                str(work / FILES["projection"][0]),
                "--output",
                str(context.outputs["scores"].resolve()),
            ],
            check=True,
            env=env,
            cwd=publisher,
        )
        report = json.loads(context.outputs["scores"].read_text())
        if (
            not all(report["exact_cached_prediction_parity"].values())
            or report["hold_selection"]
        ):
            raise ValueError("Replay parity or selection guard failed")


def run(root: Path, location: Path) -> Path:
    if location.is_absolute():
        raise ValueError("Declare relative worker input location")
    decl = stage(
        compare_graphs,
        stage_id="compare_txpert_graphs",
        inputs={
            k: input(
                k,
                path=(location / f).as_posix(),
                data_role=DataRole.TEST if k == "data" else DataRole.TRAIN,
            )
            for k, (f, _, _) in FILES.items()
        },
        outputs={
            "scores": output(relative_path="scores.json", data_role=DataRole.TEST)
        },
        file_access="declared",
        reuse="never",
    )
    # No cloud publication of publisher weights or licensed material. Their
    # public release hashes and compact derived receipts are retained only.
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=decl, output="scores", framework="torch", compute=GPU, seed=1),
            root=root,
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("Native TxPert comparison failed verification")
        return result.path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--location", type=Path, default=Path("inputs/recovered/txpert_graph_transfer")
    )
    args = parser.parse_args()
    print(run(Path.cwd(), args.location), flush=True)


if __name__ == "__main__":
    main()
