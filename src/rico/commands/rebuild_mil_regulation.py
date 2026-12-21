"""Reconstruct MIL's curated regulatory graph from original downloaded sources."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper.authoring import stage

from rico.commands.mil_prior import run_prior
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs
from rico.stages.priors.curated_regulation import curated_regulation


def execute(root: Path, source_inputs: Path) -> Path:
    """Reuse original download records and retain both regulatory edge sets."""
    root = root.resolve()
    inputs = resolve_inputs(
        root / source_inputs, root=root, expected={"dorothea", "collectri"}
    )
    compilation = stage(
        curated_regulation,
        stage_id="build_mil_curated_regulation",
        inputs=inputs,
        outputs={
            "unsigned_edges": artifact("priors/unsigned_edges.json"),
            "signed_edges": artifact("priors/signed_edges.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return run_prior(
        root,
        "model_mil_regulation_source_rebuild",
        (compilation,),
        estimator="signed_edges",
        outputs={"unsigned_edges": "unsigned_edges", "signed_edges": "signed_edges"},
    )


def main() -> None:
    """Read download references and print the completed regulatory source references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
