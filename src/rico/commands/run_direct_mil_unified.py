"""Run the paired Direct MIL retrieval-loss reconstruction through VIPER.

The command binds exact v1952/v1953 files copied under
inputs/direct_mil_legacy, declares both training-loss variants, and executes
them on the selected device.

Example:
PYTHONPATH=src python -m rico.commands.run_direct_mil_unified --root /home/machina/rico-direct-mil-unified --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from viper import execution
from viper.authoring import input as viper_input
from viper.authoring import plan
from viper.benchmark import at_least, benchmark
from viper.references import GitFileRef
from viper.repository import read_source
from viper.runtime import (
    CPUComputeSpec,
    CUDAComputeSpec,
    LocalEnvSpec,
    observe_python_env,
)

from rico.commands.run_cluster64_hopfield import _publish_scoring_truth
from rico.experiments.direct_mil import (
    HOLD_PEARSON_DELTA,
    DirectMILSourceArtifacts,
    declare_direct_mil_experiment,
)

INPUT_ROOT = Path("inputs/direct_mil_native")


def execute(root: Path, *, device: Literal["cpu", "cuda"]) -> None:
    """Execute the paired Direct MIL experiment through VIPER."""
    source = read_source(root)
    compute = (
        CUDAComputeSpec(model="NVIDIA L4", count=1)
        if device == "cuda"
        else CPUComputeSpec()
    )
    environment = LocalEnvSpec(
        compute=compute,
        lockfile=GitFileRef(
            repository=source.repository,
            commit=source.commit,
            path="pyproject.toml",
        ),
        python_env=observe_python_env(),
    )
    benchmark_test, scoring_truth = _publish_scoring_truth(
        root,
        source,
        environment,
    )

    sources = DirectMILSourceArtifacts(
        proto_identity=viper_input(
            "proto_identity",
            path=str(INPUT_ROOT / "mil_proto_identity_vectors.npz"),
            data_role="training",
        ),
        gene_catalog=viper_input(
            "gene_catalog",
            path="inputs/regenerated/gene_catalog.json",
            data_role="training",
        ),
        split_identity=viper_input(
            "split_identity",
            path="inputs/regenerated/split_identity.npz",
            data_role="training",
        ),
        coefficient_targets=viper_input(
            "coefficient_targets",
            path="inputs/regenerated/coefficient_targets.npz",
            data_role="training",
        ),
        hold_gene_shift=viper_input(
            "hold_gene_shift",
            path=str(INPUT_ROOT / "hold_gene_shift.npz"),
            data_role="training",
        ),
        gene_family=viper_input(
            "gene_family",
            path="inputs/regenerated/priors/gene_family.npz",
            data_role="training",
        ),
        protein_domains=viper_input(
            "protein_domains",
            path="inputs/regenerated/priors/protein_domains.npz",
            data_role="training",
        ),
        subcellular=viper_input(
            "subcellular",
            path="inputs/regenerated/priors/subcellular.npz",
            data_role="training",
        ),
        corum=viper_input(
            "corum",
            path="inputs/regenerated/priors/corum.npz",
            data_role="training",
        ),
        pathway_hallmark=viper_input(
            "pathway_hallmark",
            path="inputs/regenerated/priors/pathway_hallmark.npz",
            data_role="training",
        ),
        ppi_spectral=viper_input(
            "ppi_spectral",
            path="inputs/regenerated/priors/ppi_spectral.npz",
            data_role="training",
        ),
        joung_tfatlas=viper_input(
            "joung_tfatlas",
            path="inputs/regenerated/priors/joung_tfatlas.npz",
            data_role="training",
        ),
        global_control_scoring_truth=scoring_truth,
        benchmark_test=benchmark_test,
    )
    direct_mil_experiment = declare_direct_mil_experiment(sources, device=device)
    selected_benchmark = benchmark(
        benchmark_id="direct_mil_unified_retrieval_v1",
        eval_id="direct_mil_unified_retrieval",
        test=benchmark_test,
        splits={"global_control_scoring_truth": scoring_truth},
        metrics=(HOLD_PEARSON_DELTA,),
        criteria=(at_least(HOLD_PEARSON_DELTA, -1.0),),
    )
    results = {}
    for variant_id in ("historical_training_loss", "unified_training_loss"):
        result = execution.run(
            plan(
                experiment=direct_mil_experiment,
                variant=variant_id,
                benchmark=selected_benchmark,
                source=source,
                env=environment,
            ),
            repository_root=root,
        )
        results[variant_id] = {
            "status": result.status,
            "result_path": str(result.path),
            "reference": result.reference.model_dump(mode="json"),
        }
        if result.status != "succeeded":
            raise RuntimeError(
                f"Direct MIL variant {variant_id} failed: {result.status}"
            )
    print(json.dumps(results, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    """Parse repository root and compute device."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main() -> None:
    """Run the Direct MIL reconstruction."""
    args = parse_args()
    execute(args.root.resolve(), device=args.device)


if __name__ == "__main__":
    main()
