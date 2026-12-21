"""Map STRING protein associations to genes and fit the MIL interaction coordinates."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper.authoring import stage

from rico.commands.mil_prior import run_prior
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs
from rico.plans.priors.sources import declare_catalog_source_experiment
from rico.stages.priors.mil_identity import interaction_identity
from rico.stages.priors.string import string_interactions


def execute(root: Path, source_inputs: Path) -> Path:
    """Fit 112 principal components using the STRING profiles of FIT genes."""
    root = root.resolve()
    inputs = resolve_inputs(
        root / source_inputs, root=root, expected={"catalog", "partitions"}
    )
    acquisition = declare_catalog_source_experiment(
        root / "configs/priors/source_catalog.json", "string"
    )
    downloads = acquisition.variants["canonical"].stages
    graph = stage(
        string_interactions,
        stage_id="build_string_interactions",
        inputs={
            **inputs,
            "aliases": downloads["download_string_aliases"].outputs["source"],
            "links": downloads["download_string_links"].outputs["source"],
        },
        outputs={
            "graph": artifact("priors/string.npz"),
            "metadata": artifact("priors/string.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    projection = stage(
        interaction_identity,
        stage_id="fit_mil_interaction_identity",
        inputs={**inputs, "interactions": graph.outputs["graph"]},
        outputs={"identity": artifact("priors/interaction_features.pt")},
        input_roots="download",
        reuse="verified",
    )
    return run_prior(
        root,
        "model_mil_interaction_source_rebuild",
        (*downloads.values(), graph, projection),
        estimator="identity",
        outputs={"interaction_features": "identity"},
        gpu=True,
    )


def main() -> None:
    """Build the STRING graph and print the reference to its 112 coordinates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
