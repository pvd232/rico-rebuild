"""Enroll the verified native-relative GO-CAM prior on the worker without Mac dependencies."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.runs import ExternalRun
from viper.stages import StageContext, build

from rico.domain.mil.process_inputs import _check_extension
from rico.domain.mil.process_propagation import direct_edges
from rico.domain.mil.programs import process_sources, validate_process_graph
from rico.domain.mil.serialization import file_sha256
from rico.plans.model_inputs import write_references

GRAPH_RUN = "01MAKWZ7BMT3BCMPQGE7BN6KR7"
FILES = {
    "graph": (
        "native_graph.npz",
        "2045048d62f430369434b9204a680b5ed5c011fee42f21910e90f45dd99d5f61",
    ),
    "audit": (
        "native_audit.json",
        "18766bdf778dc7508a6d86e16edfd75c94d678fb980d834252a30124fc25d166",
    ),
    "original": (
        "original_native_process.npz",
        "d8b81391edccd5ab8554dd5c55b23d41f77b66f47755b39edc686cd25637ca77",
    ),
}


@build(config=BuildConfig)
def checkin_graph(context: StageContext[BuildConfig]) -> None:
    """Verify the native graph, original prefix and audit byte identities."""
    evidence = []
    for name, (filename, digest) in FILES.items():
        item = context.input_file(name)
        if file_sha256(item) != digest:
            raise ValueError("Graph evidence changed: " + name)
        with item.open() as stream:
            stream.seek(0, 2)
            size = stream.tell()
        evidence.append(dict(path=filename, sha256=digest, bytes=size))
    with (
        context.input_file("graph").open() as f,
        np.load(f, allow_pickle=False) as data,
    ):
        graph = dict(data)
    with (
        context.input_file("original").open() as f,
        np.load(f, allow_pickle=False) as data,
    ):
        _check_extension(dict(data), graph)
    validate_process_graph(graph)
    process_sources(graph)
    source, _, _ = direct_edges(graph)
    if len(graph["state_ids"]) != 20874 or len(source) != 3296:
        raise ValueError("Native-relative graph geometry differs")
    record = ExternalRun.model_validate(
        dict(
            original_id="rico/native_p7_graph/" + GRAPH_RUN,
            status="succeeded",
            config=dict(
                original_native_run=GRAPH_RUN,
                verification_scope="copy exact previously verified native artifact and recheck original prefix and typed edges",
            ),
            evidence=evidence,
        )
    )
    record.verify_files(
        {spec[0]: context.input_file(name) for name, spec in FILES.items()}
    )
    for name in FILES:
        with (
            context.input_file(name).open() as s,
            context.outputs[name].open("wb") as t,
        ):
            shutil.copyfileobj(s, t)
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")


def recover(root: Path, location: Path) -> Path:
    declaration = stage(
        checkin_graph,
        stage_id="recover_p7_native_graph",
        inputs={
            name: input(
                name, path=(location / spec[0]).as_posix(), data_role=DataRole.TRAIN
            )
            for name, spec in FILES.items()
        },
        outputs={
            **{
                name: output(relative_path=spec[0], data_role=DataRole.TRAIN)
                for name, spec in FILES.items()
            },
            "record": output(relative_path="record.json", data_role=DataRole.TRAIN),
        },
        file_access="declared",
        reuse="verified",
    )
    result = execution.run(
        plan(stage=declaration, output="graph", framework="numpy"), root=root
    )
    path = result.path.parent / "graph_reference.json"
    write_references(path, {"process": result.outputs["graph"].pointer})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--graph", type=Path, required=True)
    args = parser.parse_args()
    if args.graph.is_absolute():
        parser.error("graph directory must be relative to the repository")
    print(recover(args.root.resolve(), args.graph), flush=True)


if __name__ == "__main__":
    main()
