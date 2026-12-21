"""Reconstruct selected RICO inputs from VIPER sources without training a predictor."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from viper.artifact_values import Artifact, ArtifactPointer, StageArtifactRef
from viper.artifacts import artifact, artifact_reference
from viper.authoring import ExperimentDraft, experiment, replicate, variant
from viper.roles import DataRole
from viper.runtime import ComputeSpec

from rico.commands.compute import GPU, run_study
from rico.commands.rebuild_models import dataset_references
from rico.config import ResponseSettings
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import file_sha256
from rico.plans.control_programs import control_program_stages
from rico.plans.hopfield_sources import (
    HOPFIELD_SOURCES,
    declare_hopfield_source_pipeline,
)
from rico.plans.mil_sources import SOURCE_FILES, declare_mil_source_pipeline
from rico.plans.model_inputs import (
    ModelName,
    read_references,
    resolve_inputs,
    write_references,
)
from rico.plans.priors.family import declare_annotation_family
from rico.plans.response_sources import declare_response_source_pipeline
from rico.priors.supervised_family import BASE_RIDGE

BENCHMARK = {"benchmark_split", "benchmark_truth"}


def save_sources(
    root: Path,
    study: ExperimentDraft,
    compute: ComputeSpec,
    *,
    atlas: ArtifactPointer | None = None,
) -> Path:
    """Keep each output tied to its producer, including any reused atlas."""
    result = run_study(root, study, compute=compute)
    outputs = {
        f"{stage_id}/{name}": ArtifactPointer(
            run=result.reference,
            artifact=StageArtifactRef(stage_id=stage_id, artifact_name=name),
        )
        for stage_id, producer in study.variants["canonical"].stages.items()
        for name in producer.spec.outputs
    }
    # A reused atlas still belongs to the original run. Downstream stages
    # need that pointer alongside the new QC record and gene panels.
    if atlas is not None:
        outputs["download_k562_gwps/raw_atlas"] = atlas
    destination = result.path.parent / "source_inputs.json"
    write_references(destination, outputs)
    return destination


def build_annotations(root: Path, source_inputs: Path) -> Path:
    """Build the gene catalog and all observed terms from VIPER download pointers."""
    from rico.plans.source_foundation import publisher_annotations

    refs = read_references(root / source_inputs)
    raw = refs["atlas/raw_atlas"]
    responses = {
        "response_" + key.removeprefix("uniprot/"): artifact(pointer, root=root)
        for key, pointer in refs.items()
        if key.startswith("uniprot/")
    }
    stages = publisher_annotations(
        artifact(raw, root=root), artifact(refs["hgnc/source"], root=root), responses
    )
    study = experiment(
        experiment_id="publisher_gene_annotations",
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages["build_gene_annotations"].outputs["memberships"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    return save_sources(root, study, "cpu", atlas=raw)


def learn_controls(root: Path, source_inputs: Path) -> Path:
    """Learn control programs from the downloaded atlas and GEARS gene panel.

    Only non-targeting cells determine the QC thresholds and contribute to
    the residuals used for NMF. The normalized atlas retains all treated cells.
    Gene function annotations play no role in fitting these programs.
    """
    from rico.plans.atlas_foundation import declare_atlas_build_pipeline
    from rico.plans.gene_panels import (
        core_exclusions,
        declare_gene_panel_build_pipeline,
    )

    refs = read_references(root / source_inputs)
    raw = refs["atlas/raw_atlas"]
    atlas = artifact(raw, root=root)
    stages = declare_atlas_build_pipeline(atlas)
    stages.update(
        declare_gene_panel_build_pipeline(
            raw_atlas=atlas,
            cell_qc=stages["select_cells"].outputs["cell_qc"],
            gears_archive=artifact(refs["gears/gears_archive"], root=root),
            immediate_early_genes=core_exclusions(),
        )
    )
    residuals, bank = control_program_stages(
        stages["build_slim_atlas"].outputs["slim_atlas"],
        stages["build_gene_panels"].outputs["control_program_panel"],
    )
    study = experiment(
        experiment_id="learn_control_programs_control_qc",
        variants=(
            variant(
                "canonical",
                stages=(*stages.values(), residuals, bank),
                estimator=bank.outputs["control_program_bank"],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    return save_sources(root, study, GPU, atlas=raw)


def build_foundation(
    root: Path,
    experiment_id: str,
    *,
    source_catalog: Path,
    uniprot_pins: Path,
    raw_atlas: Path | None = None,
) -> Path:
    """Execute source preparation and publish references to its completed outputs."""
    # Only acquisition needs the aria2c executable.
    from rico.plans.atlas_foundation import K562_GWPS_REQUEST
    from rico.plans.source_foundation import declare_source_foundation_experiment

    root = root.resolve()
    pointer = None
    atlas = None
    if raw_atlas is not None:
        pointer = ArtifactPointer.model_validate_json((root / raw_atlas).read_bytes())
        atlas = artifact(pointer, root=root)
        if atlas.data_role != DataRole.TRAIN or atlas.name != "raw_atlas":
            raise ValueError("Expected the raw K562 training atlas")
        # Verification of the producing run establishes which file it wrote.
        # Check that this specific file is the K562 release used by the panel.
        saved = artifact_reference(
            pointer.run,
            pointer.artifact,
            root=root,
            benchmark_result=pointer.benchmark_result,
        )
        if (saved.sha256, saved.bytes) != (
            K562_GWPS_REQUEST.expected_body_sha256,
            K562_GWPS_REQUEST.expected_body_bytes,
        ):
            raise ValueError("Saved atlas differs from K562 Figshare file 35773219")
    study = declare_source_foundation_experiment(
        experiment_id,
        source_catalog=root / source_catalog,
        uniprot_pins=root / uniprot_pins,
        raw_atlas=atlas,
    )
    return save_sources(root, study, "cpu", atlas=pointer)


def build_responses(
    root: Path,
    source_inputs: Path,
    *,
    source_artifacts: Path | None = None,
    settings: ResponseSettings = ResponseSettings(),
    partitions: Path,
    experiment_id: str = "model_response_source_rebuild",
) -> Path:
    """Run GPU projection and matching while retaining each measurement separately."""
    root = root.resolve()
    foundation = read_references(root / source_inputs)
    raw = foundation["download_k562_gwps/raw_atlas"]
    selected = {
        "raw_atlas": raw,
        "slim_atlas": foundation["build_slim_atlas/slim_atlas"],
        "response_program_panel": foundation[
            "build_gene_panels/response_program_panel"
        ],
    }
    if source_artifacts is None:
        selected["panel"] = foundation["build_gene_panels/control_program_panel"]
    else:
        bank = read_references(root / source_artifacts)
        # A controls run publishes a stage-qualified pointer for every input
        # and output. A recovered bank contains just the named model files.
        prefix = ""
        if "build_control_program_bank/control_program_bank" in bank:
            for source in (
                "download_k562_gwps/raw_atlas",
                "build_slim_atlas/slim_atlas",
                "build_gene_panels/control_program_panel",
            ):
                if bank[source] != foundation[source]:
                    raise ValueError(
                        f"Control bank and foundation disagree on {source}"
                    )
            prefix = "build_control_program_bank/"
        elif "raw_atlas" in bank and bank["raw_atlas"] != raw:
            raise ValueError(
                "Control and response inputs must refer to the same raw atlas"
            )
        for name in ("control_program_bank", "control_program_bank_metadata"):
            selected[name] = bank[prefix + name]
    inputs = {name: artifact(ref, root=root) for name, ref in selected.items()}
    if any(value.data_role != DataRole.TRAIN for value in inputs.values()):
        raise ValueError("Projection requires training atlas, panel and program files")

    # A refit and its projection share the same slim atlas and run identity.
    stages = {}
    if source_artifacts is None:
        residuals, fitted = control_program_stages(
            inputs["slim_atlas"], inputs["panel"]
        )
        stages["build_control_residuals"] = residuals
        stages["build_control_program_bank"] = fitted
        programs = fitted.outputs["control_program_bank"]
        metadata = fitted.outputs["control_program_bank_metadata"]
    else:
        programs = inputs["control_program_bank"]
        metadata = inputs["control_program_bank_metadata"]
    stages.update(
        declare_response_source_pipeline(
            settings=settings,
            raw_atlas=inputs["raw_atlas"],
            slim_atlas=inputs["slim_atlas"],
            response_program_panel=inputs["response_program_panel"],
            control_program_bank=programs,
            control_program_bank_metadata=metadata,
            partitions=PerturbationSplitOrder.model_validate_json(
                (root / partitions).read_bytes()
            ),
        )
    )
    study = experiment(
        experiment_id=experiment_id,
        variants=(
            variant(
                "canonical",
                stages=stages,
                estimator=stages["build_response_populations"].outputs[
                    "population_responses"
                ],
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    return save_sources(root, study, GPU)


def refit_shared_family(
    root: Path,
    annotations: Path,
    source_inputs: Path,
    *,
    device: Literal["cpu", "cuda"],
    penalty: float = BASE_RIDGE,
) -> Path:
    """Replace only the shared Family reference in two new source lists.

    The recovered MIL inputs include the six files used by Hopfield. Both
    lists retain the original response dictionary and control predictions.
    The independent benchmark references stay outside these files.
    """
    root = root.resolve()
    sources = resolve_inputs(
        root / source_inputs, root=root, expected=set(SOURCE_FILES)
    )
    priors = resolve_inputs(root / annotations, root=root)
    if any(a.data_role != DataRole.TRAIN for a in priors.values()):
        raise ValueError("The annotation inputs must all be training sources")
    if file_sha256(priors["catalog"]) != file_sha256(sources["catalog"]):
        raise ValueError("The annotation and model gene catalogs differ")
    matrix, family = declare_annotation_family(
        priors, sources, device=device, penalty=penalty
    )
    study = experiment(
        # CPU and CUDA fit configurations need distinct immutable declarations.
        experiment_id=f"shared_family_full_annotations_{device}"
        + (
            ""
            if penalty == BASE_RIDGE
            else "_ridge_"
            + str(float(penalty)).replace(".", "_").replace("+", "p").replace("-", "m")
        ),
        variants=(
            variant(
                "canonical", stages=(matrix, family), estimator=family.outputs["family"]
            ),
        ),
        replicates=(replicate(seed=0),),
    )
    result = run_study(root, study, compute="cpu" if device == "cpu" else GPU)
    sources["family"] = result.outputs["family"]
    directory = result.path.parent
    for model, names in (("hopfield", HOPFIELD_SOURCES), ("mil", sorted(SOURCE_FILES))):
        write_references(
            directory / f"{model}_sources.json",
            {name: sources[name].pointer for name in names},
        )
    return directory


def assemble(
    root: Path,
    source_inputs: Path,
    *,
    model: ModelName,
    benchmark_inputs: dict[str, Artifact] | None = None,
) -> Path:
    """Keep HOLD truth separate from the measured responses used for training.

    Hopfield can reconstruct HOLD from the two atlases. MIL always requires
    saved scoring references. Both models accept the same benchmark file.
    """
    root = root.resolve()
    inputs = resolve_inputs(root / source_inputs, root=root)
    if BENCHMARK.intersection(inputs):
        if benchmark_inputs is not None or not BENCHMARK.issubset(inputs):
            raise ValueError("Supply one complete benchmark split and truth pair")
        benchmark_inputs = {k: inputs.pop(k) for k in BENCHMARK}
    benchmark = None
    if benchmark_inputs is not None:
        if set(benchmark_inputs) != BENCHMARK or any(
            a.data_role != DataRole.BENCHMARK for a in benchmark_inputs.values()
        ):
            raise ValueError("Saved benchmark inputs require split and truth artifacts")
        benchmark = {k: v.pointer for k, v in benchmark_inputs.items()}
    if model == "mil":
        if benchmark is None:
            raise ValueError("MIL assembly requires saved benchmark split and truth")
        stages = (declare_mil_source_pipeline(inputs),)
        output = "response_data"
    else:
        stages = declare_hopfield_source_pipeline(
            inputs, rebuild_truth=benchmark is None
        )
        output = "responses"
    study = experiment(
        experiment_id=f"model_{model}_source_rebuild",
        variants=(
            variant("canonical", stages=stages, estimator=stages[0].outputs[output]),
        ),
        replicates=(replicate(seed=0),),
    )
    result = run_study(root, study, compute=GPU)
    path = result.path.parent / "model_inputs.json"
    write_references(
        path, dataset_references(result.reference, model, benchmark=benchmark)
    )
    return path


def main() -> None:
    """Select the measurements to reconstruct. Each command prints its output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    actions = parser.add_subparsers(dest="action", required=True)
    annotations = actions.add_parser(
        "annotations", help="Build the catalog and memberships from publisher downloads"
    )
    annotations.add_argument("source_inputs", type=Path)
    controls = actions.add_parser(
        "controls", help="Fit control programs from publisher downloads"
    )
    controls.add_argument("source_inputs", type=Path)
    foundation = actions.add_parser(
        "foundation", help="Build atlas, gene panels and annotations"
    )
    foundation.add_argument("--experiment-id", default="model_source_foundation")
    foundation.add_argument("--raw-atlas", type=Path)
    foundation.add_argument(
        "--source-catalog",
        type=Path,
        default=Path("configs/priors/source_catalog.json"),
    )
    foundation.add_argument(
        "--uniprot-pins",
        type=Path,
        default=Path("configs/priors/uniprot_feature_sources.json"),
    )
    responses = actions.add_parser(
        "responses",
        help="Fit or reuse control programs and reconstruct expression changes",
    )
    responses.add_argument(
        "--source-artifacts",
        type=Path,
        help="Pointers to saved control programs and metadata. Omit to refit.",
    )
    responses.add_argument(
        "--partitions", type=Path, default=Path("configs/inputs/model_partition.json")
    )
    responses.add_argument("--experiment-id", default="model_response_source_rebuild")
    family = actions.add_parser(
        "family", help="Refit the annotation regression for both models"
    )
    family.add_argument("--annotations", type=Path, required=True)
    family.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    family.add_argument("--penalty", type=float, default=BASE_RIDGE)
    dataset = actions.add_parser(
        "dataset", help="Assemble the inputs for one predictor"
    )
    dataset.add_argument("--model", choices=("mil", "hopfield"), required=True)
    dataset.add_argument("--benchmark-inputs", type=Path)
    for command in (responses, family, dataset):
        command.add_argument("--source-inputs", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "annotations":
        print(build_annotations(root, args.source_inputs))
        return
    if args.action == "controls":
        print(learn_controls(root, args.source_inputs))
        return
    if args.action == "foundation":
        path = build_foundation(
            root,
            args.experiment_id,
            source_catalog=args.source_catalog,
            uniprot_pins=args.uniprot_pins,
            raw_atlas=args.raw_atlas,
        )
    elif args.action == "responses":
        path = build_responses(
            root,
            args.source_inputs,
            source_artifacts=args.source_artifacts,
            partitions=args.partitions,
            experiment_id=args.experiment_id,
        )
    elif args.action == "family":
        path = refit_shared_family(
            root,
            args.annotations,
            args.source_inputs,
            device=args.device,
            penalty=args.penalty,
        )
    else:
        benchmark = None
        if args.benchmark_inputs:
            benchmark = resolve_inputs(
                root / args.benchmark_inputs, root=root, expected=BENCHMARK
            )
        path = assemble(
            root, args.source_inputs, model=args.model, benchmark_inputs=benchmark
        )
    print(path)


if __name__ == "__main__":
    main()
