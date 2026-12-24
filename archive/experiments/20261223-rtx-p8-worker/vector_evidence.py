"""Verify the RTX cell-index comparison and bind it to the VIPER dispatch receipts."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from viper import api, artifact, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

RUNS = {
    123465: "01MAH7KVWFMZWANVHJN2XF4HV5",
    123466: "01MAH7KVWF6W7WC8H6CQ49E84S",
}


def members(payload: bytes) -> dict[str, bytes]:
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload)) as bundle:
        for item in bundle:
            stream = bundle.extractfile(item)
            if stream is None or item.name in files:
                raise ValueError(item.name)
            files[item.name] = stream.read()
    return files


@build(config=BuildConfig)
def verify(context: StageContext[BuildConfig]) -> None:
    timings = {}
    weights = []
    for seed, run in RUNS.items():
        submission = json.loads(context.input_file(f"job{seed}").read_bytes())
        raw = context.input_file(f"data{seed}").read_bytes()
        files = members(raw)
        code = files["vector_variant.py"]
        key = hashlib.sha256(
            code + files["vector_fit.sh"] + str(seed).encode()
        ).hexdigest()
        if key != submission["key"] or files["vector.key"].decode().strip() != key:
            raise ValueError("Dispatch key mismatch")
        spec = json.loads(files[f"run_P_16_1223_original_G/b_{seed}/spec.json"])
        manifest = files["P_16_1223/work/sensitivity/independent/manifest.json"]
        if spec["manifest"] != hashlib.sha256(manifest).hexdigest():
            raise ValueError("Input manifest mismatch")
        if spec["patches"]["vector_variant"] != hashlib.sha256(code).hexdigest():
            raise ValueError("Trainer source mismatch")
        timing = json.loads(files["vector-parity.json"])
        timings[run] = dict(
            seed=seed,
            worker=submission["vm"],
            manifest=spec["manifest"],
            digest=timing["gather_sha"],
            reference=timing["reference_s"],
            vector=timing["vector_s"],
            speedup=timing["reference_s"] / timing["vector_s"],
        )
        with np.load(io.BytesIO(files["rel.npz"]), allow_pickle=False) as data:
            weights.append(dict(data))
        context.outputs[f"bundle{seed}"].write_bytes(raw)
    if len({row["digest"] for row in timings.values()}) != 1:
        raise ValueError("Worker cell draws differ")
    differences = {
        k: float(np.max(np.abs(weights[0][k] - weights[1][k]))) for k in weights[0]
    }
    context.outputs["report"].write_text(
        json.dumps(
            dict(
                scope="Cell-index construction only",
                timings=timings,
                max_abs=differences,
            ),
            allow_nan=False,
        )
    )


def main() -> None:
    inputs = []
    outputs = {"report": output(relative_path="timings.json", data_role=DataRole.TRAIN)}
    for seed, run in RUNS.items():
        submitted = artifact(
            run, "submission", stage=f"dispatch_cell16_{seed}"
        ).read_bytes()
        path = Path(f"inputs/dispatch{seed}.json")
        path.write_bytes(submitted)
        inputs.append(input(f"job{seed}", path=str(path), data_role=DataRole.TRAIN))
        inputs.append(
            input(
                f"data{seed}", path=f"inputs/vector{seed}.tgz", data_role=DataRole.TRAIN
            )
        )
        outputs[f"bundle{seed}"] = output(
            relative_path=f"fit{seed}.tgz", data_role=DataRole.TRAIN
        )
    job = stage(
        verify,
        stage_id="verify_cell_gather",
        inputs=tuple(inputs),
        outputs=outputs,
        file_access="declared",
    )
    result = execution.run(
        plan(stage=job, seed=1223, output="report", framework="numpy")
    )
    print(api.verify_run(run=result.path).run_id, result.outputs["report"].read_bytes())


if __name__ == "__main__":
    main()
