"""Reconstruct MIL chromatin tensors from original ENCODE and AlphaGenome downloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from viper.authoring import StageInputDraft, stage
from viper.http import HttpRequestSpec

from rico.commands.mil_prior import download_source, run_prior
from rico.plans.mil import artifact
from rico.plans.model_inputs import resolve_inputs
from rico.stages.priors.regulatory_evidence import regulatory_evidence

FILENAMES = {
    "abc": "abc.bed.gz",
    "ccre": "ccre.bed.gz",
    "gene_cache": "gene_coordinates.npz",
    "region_profiles": "region_profiles.npz",
    "region_metadata": "K562_metadata.json",
    "binding_mapping": "K562_binding_mapping.json",
}


def execute(root: Path, source_inputs: Path) -> Path:
    """Retain raw measurements and fit feature statistics only on FIT-linked regions."""
    root = root.resolve()
    inputs: dict[str, StageInputDraft] = dict(
        resolve_inputs(
            root / source_inputs, root=root, expected={"catalog", "partitions", "hgnc"}
        )
    )
    sources = json.loads(
        (root / "configs/inputs/regulatory_evidence_sources.json").read_bytes()
    )
    if set(sources) != set(FILENAMES):
        raise ValueError("Regulatory evidence source names differ")
    acquisitions = []
    for name, value in sources.items():
        request = HttpRequestSpec.model_validate(value)
        acquisition = download_source(
            f"download_regulatory_{name}",
            request,
            f"sources/{FILENAMES[name]}",
            redirects=2,
            redirect_hosts=("encode-public.s3.amazonaws.com",)
            if request.url.host == "www.encodeproject.org"
            else (),
        )
        acquisitions.append(acquisition)
        inputs[name] = acquisition.outputs["source"]
    compilation = stage(
        regulatory_evidence,
        stage_id="build_mil_regulatory_evidence",
        inputs=inputs,
        outputs={
            "features": artifact("priors/regulatory_features.npz"),
            "metadata": artifact("priors/regulatory_evidence.json"),
        },
        input_roots="download",
        reuse="verified",
    )
    return run_prior(
        root,
        "model_mil_regulatory_evidence_source_rebuild",
        (*acquisitions, compilation),
        estimator="features",
        outputs={"regulatory_assets": "features"},
    )


def main() -> None:
    """Print the reference to the chromatin and transcription factor features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(execute(args.root, args.source_inputs))


if __name__ == "__main__":
    main()
