"""Download the original GenePT embeddings and reconstruct the MIL text prior."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper.authoring import stage
from viper.http import HttpRequestSpec

from rico.commands.mil_prior import download_source, run_prior
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs
from rico.stages.priors.genept import genept_identity


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist the publisher's archive and the FIT-fitted projection separately."""
    root = root.resolve()
    inputs = resolve_inputs(
        root / source_inputs, root=root, expected={"catalog", "partitions"}
    )
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/genept_source.json").read_bytes()
    )
    acquisition = download_source(
        "download_genept_embeddings", request, "source/data_embedding.zip", redirects=5
    )
    projection = stage(
        genept_identity,
        stage_id="fit_mil_genept_identity",
        inputs={**inputs, "source": acquisition.outputs["source"]},
        outputs={"identity": artifact("priors/genept64.pt")},
        input_roots="download",
        reuse="verified",
    )
    return run_prior(
        root,
        "model_mil_genept_source_rebuild",
        (acquisition, projection),
        estimator="identity",
        outputs={"genept64": "identity"},
        gpu=True,
        seed=123561,
    )


def main() -> None:
    """Read source references and print the completed GenePT input reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
