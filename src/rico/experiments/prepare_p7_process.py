"""Bind one checked six-source process artifact to an existing native MIL bank on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper import execution
from viper.artifacts import artifact
from viper.authoring import plan, stage
from viper.outputs import output
from viper.roles import DataRole

from rico.domain.mil.process_inputs import BANK_FILES
from rico.plans.model_inputs import read_references, write_references
from rico.stages.mil.sources import extend_process_prior


def prepare(root: Path, model_inputs: Path, graph_reference: Path) -> Path:
    """Resolve only FIT/TUNE artifacts and the explicit graph; preserve other pointers."""
    refs = read_references(root / model_inputs)
    graph = read_references(root / graph_reference)["process"]
    bindings = {
        name: artifact(refs[name], root=root) for name in (*BANK_FILES, "manifest")
    }
    if any(a.data_role != DataRole.TUNE for a in bindings.values()):
        raise ValueError("Expected a native FIT/TUNE prepared bank")
    process = artifact(graph, root=root)
    if process.data_role != DataRole.TRAIN:
        raise ValueError("Expected a checked training process prior")
    declaration = stage(
        extend_process_prior,
        stage_id="extend_p7_process_prior",
        inputs={**bindings, "process": process},
        outputs={
            "response_data": output(
                relative_path="response_data.pt", data_role=DataRole.TUNE
            ),
            "manifest": output(relative_path="manifest.json", data_role=DataRole.TUNE),
            "receipt": output(
                relative_path="process_extension.json", data_role=DataRole.TUNE
            ),
        },
        file_access="declared",
        reuse="verified",
    )
    result = execution.run(
        plan(stage=declaration, output="response_data", framework="torch"), root=root
    )
    refs.update({k: result.outputs[k].pointer for k in ("response_data", "manifest")})
    path = result.path.parent / "model_inputs.json"
    write_references(path, refs)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model-inputs", type=Path, required=True)
    parser.add_argument("--graph-reference", type=Path, required=True)
    args = parser.parse_args()
    print(
        prepare(args.root.resolve(), args.model_inputs, args.graph_reference),
        flush=True,
    )


if __name__ == "__main__":
    main()
