"""Enroll the exact retained G annotation and STRING availability sources locally."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from viper import execution
from viper.authoring import input, plan, stage
from viper.config import BuildConfig
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, build

from rico.domain.mil.learned_identity import ANNOTATION_SHA, AVAILABILITY_SHA
from rico.domain.mil.serialization import file_sha256
from rico.plans.model_inputs import read_references, write_references

FILES = {
    "annotations": ("priors.npz", ANNOTATION_SHA),
    "string_availability": ("availability.npz", AVAILABILITY_SHA),
}


@build(config=BuildConfig)
def recover_sources(context: StageContext[BuildConfig]) -> None:
    """Retain unlabelled historical priors without asserting a new source execution."""
    for name, (_, digest) in FILES.items():
        item = context.input_file(name)
        if file_sha256(item) != digest:
            raise ValueError("G source differs: " + name)
        with item.open() as source, context.outputs[name].open("wb") as target:
            shutil.copyfileobj(source, target)


def recover(root: Path, location: Path) -> Path:
    decl = stage(
        recover_sources,
        stage_id="recover_g_identity_sources",
        inputs={
            k: input(k, path=(location / f).as_posix(), data_role=DataRole.TRAIN)
            for k, (f, _) in FILES.items()
        },
        outputs={
            k: output(relative_path=f, data_role=DataRole.TRAIN)
            for k, (f, _) in FILES.items()
        },
        file_access="declared",
        reuse="verified",
    )
    result = execution.run(
        plan(stage=decl, output="annotations", framework="numpy"), root=root
    )
    refs = result.path.parent / "g_sources.json"
    write_references(refs, {k: result.outputs[k].pointer for k in FILES})
    return refs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--location", type=Path, required=True)
    p.add_argument("--model-inputs", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    result = recover(root, a.location)
    if a.model_inputs is not None:
        if a.output is None:
            p.error("--model-inputs requires --output")
        refs = read_references(root / a.model_inputs)
        refs.update(read_references(result))
        write_references(root / a.output, refs)
        result = root / a.output
    print(result, flush=True)


if __name__ == "__main__":
    main()
