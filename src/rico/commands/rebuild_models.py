"""Connect existing reconstruction commands through native artifact manifests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from pydantic import TypeAdapter
from viper.benchmark import RunArtifactDraft

from rico.commands import (
    rebuild_control,
    rebuild_control_programs,
    rebuild_family,
    rebuild_hopfield_dictionary,
    rebuild_hopfield_inputs,
    rebuild_interactions,
    rebuild_mil_depmap,
    rebuild_mil_genept,
    rebuild_mil_inputs,
    rebuild_mil_interaction,
    rebuild_mil_process,
    rebuild_mil_regulation,
    rebuild_mil_regulatory_evidence,
    rebuild_response_sources,
    rebuild_source_foundation,
)

References = dict[str, RunArtifactDraft]


def read_references(path: Path) -> References:
    """Validate a complete named native-reference mapping before connecting it."""
    return TypeAdapter(References).validate_json(path.read_bytes())


def write_json(path: Path, value: object) -> None:
    """Replace an orchestration index atomically after its producer completes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def write_references(path: Path, values: References) -> None:
    """Serialize existing Viper references without introducing another artifact format."""
    write_json(
        path, {name: value.model_dump(mode="json") for name, value in values.items()}
    )


def step(
    directory: Path, name: str, inputs: References, command: Callable[[Path], Path]
) -> References:
    """Reuse a completed command's references and reject changed input bindings."""
    request = directory / name / "inputs.json"
    completed = directory / name / "outputs.json"
    if request.exists() and read_references(request) != inputs:
        raise ValueError(f"Inputs changed for {name}; use a new run ID")
    if completed.exists():
        return read_references(completed)
    write_references(request, inputs)
    print(f"reconstruct: {name}", flush=True)
    result = read_references(command(request))
    write_references(completed, result)
    return result


def build_inputs(
    root: Path, run_id: str, *, refit_control_programs: bool = False
) -> dict[str, Path]:
    """Wire shared fits, selected priors and both final dataset assemblies once."""
    directory = root / "experiments" / run_id / "records" / "reconstruction"
    configuration = {
        str(path.relative_to(root)): json.loads(path.read_bytes())
        for path in sorted((root / "configs").rglob("*.json"))
    }
    configuration["refit_control_programs"] = refit_control_programs
    bound = directory / "configuration.json"
    if bound.exists() and json.loads(bound.read_bytes()) != configuration:
        raise ValueError("Reconstruction settings changed; use a new run ID")
    write_json(bound, configuration)
    foundation = step(
        directory,
        "foundation",
        {},
        lambda _: rebuild_source_foundation.execute(
            root,
            run_id + "_foundation",
            source_catalog=Path("configs/priors/source_catalog.json"),
            uniprot_pins=Path("configs/priors/uniprot_feature_sources.json"),
        ),
    )
    raw = foundation["download_k562_gwps/raw_atlas"]
    slim = foundation["build_slim_atlas/slim_atlas"]
    if refit_control_programs:
        bank = step(
            directory,
            "control_programs",
            {
                "raw_atlas": raw,
                "slim_atlas": slim,
                "panel": foundation["build_gene_panels/control_program_panel"],
            },
            lambda path: rebuild_control_programs.execute(root, path),
        )
    else:
        bank = read_references(root / "configs/inputs/response_source_artifacts.json")
        bank["raw_atlas"] = raw
    bank_path = directory / "control_program_sources.json"
    write_references(bank_path, bank)
    response = step(
        directory,
        "response",
        {**foundation, **bank},
        lambda path: rebuild_response_sources.execute(
            root,
            source_inputs=path,
            source_artifacts=bank_path,
            partitions=Path("configs/inputs/model_partition.json"),
            experiment_id=run_id + "_responses",
        ),
    )
    catalog = foundation["build_k562_gene_catalog/gene_catalog"]
    request = foundation["build_k562_gene_catalog/uniprot_request_manifest"]
    partitions = response["build_perturbation_splits/perturbation_splits"]
    geometry = response["fit_response_geometry/response_geometry"]
    populations = response["build_response_populations/population_responses"]
    control_state = response["build_control_state_projection/control_state"]
    family = step(
        directory,
        "family",
        {
            "catalog": catalog,
            "memberships": foundation["build_modern_annotations/memberships"],
            "annotation_metadata": foundation["build_modern_annotations/metadata"],
            "response_geometry": geometry,
            "partitions": partitions,
        },
        lambda path: rebuild_family.execute(root, path),
    )
    physical_sources = read_references(
        root / "configs/inputs/interaction_source_artifacts.json"
    )
    physical_sources.update(catalog=catalog, request_manifest=request)
    physical = step(
        directory,
        "physical_interactions",
        physical_sources,
        lambda path: rebuild_interactions.execute(root, path),
    )
    annotation = {
        "annotation/catalog": catalog,
        "annotation/request_manifest": request,
        "annotation/source_index": foundation["index_uniprot_sources/source_index"],
        "annotation/hgnc_complete_set": foundation["download_hgnc_complete_set/source"],
    }
    for name, reference in foundation.items():
        if name.startswith("download_uniprot_"):
            chunk = name.split("/", 1)[0].removeprefix("download_uniprot_")
            annotation["annotation/response_" + chunk] = reference
    control = step(
        directory,
        "control",
        {
            "catalog": catalog,
            "main_family": family["family"],
            "response_geometry": geometry,
            "partitions": partitions,
            "ppi_spectral": physical["ppi_spectral"],
            "corum": physical["corum"],
            "control_state": control_state,
            "population_responses": populations,
            **annotation,
        },
        lambda path: rebuild_control.execute(root, path),
    )
    dictionary = step(
        directory,
        "dictionary",
        {
            "population_responses": populations,
            "partitions": partitions,
        },
        lambda path: rebuild_hopfield_dictionary.execute(root, path),
    )
    shared = {
        "catalog": catalog,
        "partitions": partitions,
        "population_responses": populations,
        "family": family["family"],
        "dictionary": dictionary["dictionary"],
        "control_components": control["zero"],
    }
    hopfield = step(
        directory,
        "hopfield",
        {
            **shared,
            "control_state": control_state,
            "raw_atlas": raw,
            "slim_atlas": slim,
        },
        lambda path: rebuild_hopfield_inputs.execute(root, path),
    )
    identity_inputs = {"catalog": catalog, "partitions": partitions}
    string = step(
        directory,
        "string",
        identity_inputs,
        lambda path: rebuild_mil_interaction.execute(root, path),
    )
    genept = step(
        directory,
        "genept",
        identity_inputs,
        lambda path: rebuild_mil_genept.execute(root, path),
    )
    depmap = step(
        directory,
        "depmap",
        {"catalog": catalog},
        lambda path: rebuild_mil_depmap.execute(root, path),
    )
    process = step(
        directory,
        "process",
        {
            **identity_inputs,
            "hgnc": annotation["annotation/hgnc_complete_set"],
            "corum": physical_sources["corum"],
        },
        lambda path: rebuild_mil_process.execute(root, path),
    )
    regulation = step(
        directory,
        "regulation",
        read_references(root / "configs/inputs/mil_regulation_source_artifacts.json"),
        lambda path: rebuild_mil_regulation.execute(root, path),
    )
    regulatory = step(
        directory,
        "regulatory",
        {
            **identity_inputs,
            "hgnc": annotation["annotation/hgnc_complete_set"],
        },
        lambda path: rebuild_mil_regulatory_evidence.execute(root, path),
    )
    mil = step(
        directory,
        "mil",
        {
            **shared,
            "response_geometry": geometry,
            "cell_pool": response["fit_response_geometry/cell_pool"],
            "ppi112": string["ppi112"],
            "genept": genept["genept64"],
            "depmap": depmap["depmap"],
            "process": process["process_exposures"],
            "regulatory": regulatory["regulatory_assets"],
            **regulation,
            "benchmark_split": hopfield["benchmark_split"],
            "benchmark_truth": hopfield["benchmark_truth"],
        },
        lambda path: rebuild_mil_inputs.execute(root, path),
    )
    result = {}
    for model, values in (("mil", mil), ("hopfield", hopfield)):
        path = directory / (model + "_model_inputs.json")
        write_references(path, values)
        result[model] = path
    return result
