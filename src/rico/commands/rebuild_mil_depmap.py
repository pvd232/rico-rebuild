"""Download the original DepMap gene effects and reconstruct the MIL coessentiality prior."""

from __future__ import annotations

import argparse
from pathlib import Path

from viper.authoring import stage
from viper.http import HttpRequestSpec

from rico.commands.mil_prior import download_source, run_prior
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs
from rico.stages.priors.depmap import depmap_relation


def execute(root: Path, source_inputs: Path) -> Path:
    """Persist the publisher's CSV and the reconstructed relation separately."""
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root, expected={"catalog"})
    request = HttpRequestSpec.model_validate_json(
        (root / "configs/inputs/depmap_source.json").read_bytes()
    )
    acquisition = download_source(
        "download_depmap_gene_effects",
        request,
        "source/CRISPRGeneEffect.csv",
        redirects=5,
        redirect_hosts=("s3-eu-west-1.amazonaws.com",),
    )
    projection = stage(
        depmap_relation,
        stage_id="build_mil_depmap_relation",
        inputs={**inputs, "source": acquisition.outputs["source"]},
        outputs={
            "relation": artifact("priors/depmap_relation.npz"),
            "metadata": artifact("priors/depmap_metadata.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return run_prior(
        root,
        "model_mil_depmap_source_rebuild",
        (acquisition, projection),
        estimator="relation",
        outputs={"depmap": "relation"},
    )


def main() -> None:
    """Read source references and print the completed DepMap input reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
