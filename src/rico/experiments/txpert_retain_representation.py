"""Enroll compact frozen RICO query features, with no evaluation outcomes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from viper import api, execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build
from viper.storage import workflow

FILES = {
    "representations": "representations.npz",
    "audit": "audit.json",
    "result": "result.json",
    "resolved": "resolved.yaml",
    "checksums": "SHA256SUMS",
}
REMOTE = "01MAMJ8PW1Q0NQ2P657NEQ6DV8"


@build(config=BuildConfig)
def retain(context: StageContext[BuildConfig]) -> None:
    """Verify exact extracted queries and recorded lineage before local enrollment."""
    raw = {name: context.input_file(name).read_bytes() for name in FILES}
    checksums = {
        name: digest
        for digest, name in (
            line.split() for line in raw["checksums"].decode().splitlines()
        )
    }
    for name, filename in FILES.items():
        if (
            name != "checksums"
            and hashlib.sha256(raw[name]).hexdigest() != checksums[filename]
        ):
            raise ValueError("Compact extraction checksum differs")
    projection_bytes = context.input_file("projection").read_bytes()
    if (
        hashlib.sha256(projection_bytes).hexdigest()
        != "275095c3e97cf77faf8436240c116b9038575bcbae5f49318bcd3ffca6c5337f"
    ):
        raise ValueError("Projection identity differs")
    projection = json.loads(projection_bytes)
    audit = json.loads(raw["audit"])
    result = json.loads(raw["result"])
    if (
        audit["tune_hold_targets_loaded"] is not False
        or audit["fit_graph_observations"] != 733
        or audit["source_training_run"] != "01MAM3XKBMD35ZYGKJWY4FB79T"
        or audit["source_sha256"]["manifest"]
        != "ca14c73a3626500fa0348043c66df3b38894abd0cd3b91a483c65d653590834c"
        or audit["representations_sha256"] != checksums["representations.npz"]
        or result["error"] is not None
        or result["invocation"]["context"]["run_id"] != REMOTE
        or REMOTE not in raw["resolved"].decode()
    ):
        raise ValueError("Restricted representation lineage differs")
    with np.load(io.BytesIO(raw["representations"]), allow_pickle=False) as data:
        if set(data.files) != {
            "node_indices",
            "perts",
            "splits",
            "graph_on",
            "graph_off",
        }:
            raise ValueError("Only unlabeled query features are permitted")
        nodes = np.concatenate(
            [
                np.asarray(projection["split_indices"][s])
                for s in ("fit", "tune", "hold")
            ]
        )
        np.testing.assert_array_equal(data["node_indices"], nodes)
        np.testing.assert_array_equal(
            data["perts"], [projection["node_axis"][i] for i in nodes]
        )
        np.testing.assert_array_equal(
            data["splits"], ["fit"] * 733 + ["tune"] * 82 + ["hold"] * 272
        )
        for name in ("graph_on", "graph_off"):
            value = data[name]
            if value.shape != (1087, 128) or not np.isfinite(value).all():
                raise ValueError("Query features differ")
            np.testing.assert_allclose(
                np.linalg.norm(value, axis=1), 1, rtol=1e-5, atol=1e-6
            )
    record = ExternalRun.model_validate(
        {
            "original_id": f"rico/txpert-query-features/{REMOTE}",
            "status": "succeeded",
            "seed": 123465,
            "config": {
                "native_source_run": REMOTE,
                "verification_scope": "Exact retained query array bytes, axes, FIT-only source audit and native execution receipt; no outcome arrays or model weights",
            },
            "evidence": [
                {
                    "path": FILES[name],
                    "sha256": hashlib.sha256(value).hexdigest(),
                    "bytes": len(value),
                }
                for name, value in raw.items()
            ],
        }
    )
    record.verify_files(
        {filename: context.input_file(name) for name, filename in FILES.items()}
    )
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")
    context.outputs["representations"].write_bytes(raw["representations"])
    context.outputs["audit"].write_bytes(raw["audit"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    declaration = stage(
        retain,
        stage_id="retain_txpert_rico_representation",
        inputs={
            **{
                name: input(
                    name,
                    path=(args.location / filename).as_posix(),
                    data_role=DataRole.TRAIN,
                )
                for name, filename in FILES.items()
            },
            "projection": input(
                "projection", path=args.projection.as_posix(), data_role=DataRole.TRAIN
            ),
        },
        outputs={
            "representations": output(
                relative_path="representations.npz", data_role=DataRole.TRAIN
            ),
            "audit": output(relative_path="audit.json", data_role=DataRole.TRAIN),
            "record": output(relative_path="record.json", data_role=DataRole.TRAIN),
        },
        file_access="declared",
        reuse="verified",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="representations", framework="numpy"),
            root=root,
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("Compact representation retention failed")
        print(result.path, flush=True)


if __name__ == "__main__":
    main()
