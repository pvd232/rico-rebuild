"""Download original process sources and reconstruct MIL's direct process exposures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper.authoring import StageInputDraft, stage
from viper.http import HttpRequestSpec

from rico.commands.mil_prior import download_source, run_prior
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs
from rico.stages.priors.process_exposures import process_exposures


def execute(root: Path, source_inputs: Path) -> Path:
    """Map perturbations to reactions, protein complexes and mitochondrial processes."""
    root = root.resolve()
    inputs: dict[str, StageInputDraft] = dict(
        resolve_inputs(
            root / source_inputs,
            root=root,
            expected={"catalog", "partitions", "hgnc", "corum"},
        )
    )
    sources = json.loads((root / "configs/inputs/process_sources.json").read_bytes())
    if set(sources) != {"reactome", "mitocarta", "transcripts"}:
        raise ValueError("MIL process source names differ")
    acquisitions = []
    for name, value in sources.items():
        request = HttpRequestSpec.model_validate(value)
        acquisition = download_source(
            f"download_process_{name}", request, f"sources/{name}"
        )
        acquisitions.append(acquisition)
        inputs[name] = acquisition.outputs["source"]
    compilation = stage(
        process_exposures,
        stage_id="build_mil_process_exposures",
        inputs=inputs,
        outputs={
            "graph": artifact("priors/process_exposures.npz"),
            "metadata": artifact("priors/process_exposures.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return run_prior(
        root,
        "model_mil_process_source_rebuild",
        (*acquisitions, compilation),
        estimator="graph",
        outputs={"process_exposures": "graph"},
    )


def main() -> None:
    """Print the reference to the gene and process membership arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
