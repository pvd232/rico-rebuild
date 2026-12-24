"""Enroll the exact historical six-source process prior, without rerunning its compiler."""

from __future__ import annotations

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
from viper.storage import workflow

from rico.domain.mil.programs import (
    PROCESS_SOURCES,
    process_sources,
    validate_process_graph,
)

ROOT = "experiments/p7_prior_checkin"
ORIGINAL = "inputs/recovered/p7_prior"
FILES = {"graph": "graph.npz", "compiler": "compiler.txt", "trial": "trial.json"}


@build(config=BuildConfig)
def checkin(context: StageContext[BuildConfig]) -> None:
    """Verify original bytes/schema and publish them as declared training prior inputs."""
    record = ExternalRun.model_validate_json(context.input_file("record").read_bytes())
    record.verify_files(
        {filename: context.input_file(name) for name, filename in FILES.items()}
    )
    with (
        context.input_file("graph").open() as stream,
        np.load(stream, allow_pickle=False) as data,
    ):
        arrays = dict(data)
    validate_process_graph(arrays)
    sources = process_sources(arrays)
    groups = arrays["process_group"].copy()
    groups[groups < 0] = int(groups.max()) + 1
    unique = np.unique(np.stack((sources, groups), axis=1), axis=0)
    if (
        len(sources) != 15805
        or len(arrays["hgnc_ids"]) != 2057
        or len(arrays["seed_query"]) != 81752
        or len(unique) != 4502
        or len(np.unique(sources)) != len(PROCESS_SOURCES)
    ):
        raise ValueError("P74 process graph geometry differs")
    for name in FILES:
        with (
            context.input_file(name).open() as stream,
            context.outputs[name].open("wb") as target,
        ):
            shutil.copyfileobj(stream, target)
    context.outputs["record"].write_text(record.model_dump_json(indent=2) + "\n")


def main() -> None:
    """One local-only ordinary stage. Original execution status remains unknown."""
    declaration = stage(
        checkin,
        stage_id="checkin_p7_process_prior",
        inputs=(
            input("record", path=f"{ROOT}/record.json", data_role=DataRole.TRAIN),
            *(
                input(name, path=f"{ORIGINAL}/{filename}", data_role=DataRole.TRAIN)
                for name, filename in FILES.items()
            ),
        ),
        outputs={
            **{
                name: output(relative_path=filename, data_role=DataRole.TRAIN)
                for name, filename in FILES.items()
            },
            "record": output(relative_path="record.json", data_role=DataRole.TRAIN),
        },
        file_access="declared",
        reuse="never",
    )
    with workflow(Path.cwd(), destination="local"):
        result = execution.run(
            plan(stage=declaration, output="graph", framework="numpy")
        )
    print(result.path, flush=True)


if __name__ == "__main__":
    main()
