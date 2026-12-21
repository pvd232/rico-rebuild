"""Build the Hopfield and MIL datasets from the same gene catalog and FIT responses."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from viper.repository import read_source

from rico.commands import recover_model_sources
from rico.config import ResponseProgramBankConfig, ResponseSettings
from rico.domain.control import ControlPredictorConfig
from rico.files import write_json_atomic
from rico.hashing import sha256_file
from rico.plans.model_inputs import (
    ModelName,
    References,
    read_references,
    write_references,
)
from rico.priors.supervised_family import BASE_RIDGE


class ReconstructionConfig(ResponseSettings):
    """Define the observations that train both models and the correction they predict.

    Subtraction changes FIT expression before the dictionary and teacher are
    fitted. Correction selects the shift added to model predictions. Matched
    responses with zero correction are the reference recipe.
    """

    model_config = ConfigDict(extra="forbid")
    correction: Literal["zero", "direct_ridge", "control_components"] = "zero"
    dictionary: ResponseProgramBankConfig = ResponseProgramBankConfig(
        refit_scope="fit_only"
    )
    family_penalty: float = Field(default=BASE_RIDGE, gt=0, allow_inf_nan=False)
    predictor: ControlPredictorConfig = ControlPredictorConfig(
        device="cuda", refit_scope="fit_only"
    )

    @field_validator("projection", "predictor", "dictionary", mode="before")
    @classmethod
    def apply_study_defaults(cls, value: object, info: ValidationInfo) -> object:
        """Keep the study's FIT scope, device and NNLS budget across partial overrides."""
        if isinstance(value, dict) and info.field_name is not None:
            default = cls.model_fields[info.field_name].default
            if isinstance(default, BaseModel):
                return {**default.model_dump(mode="json"), **value}
        return value

    @model_validator(mode="after")
    def check_predictor(self) -> Self:
        if self.subtraction == "global" and self.correction != "zero":
            raise ValueError(
                "Global responses already use the scoring reference. Select zero correction."
            )
        if self.dictionary.refit_scope != "fit_only":
            raise ValueError("The response dictionary requires FIT supervision")
        if self.predictor.refit_scope != "fit_only":
            raise ValueError("Control clusters must be fitted on FIT cells only")
        return self


def step(
    directory: Path, name: str, inputs: References, command: Callable[[Path], Path]
) -> References:
    """Reuse a completed stage only when its saved input pointers still match.

    An interrupted fit leaves inputs.json behind. A retry may run the same
    fit again. Without that file we cannot tell which genes, perturbation
    split or control programs produced an existing outputs.json.
    """
    request = directory / name / "inputs.json"
    completed = directory / name / "outputs.json"
    if request.exists():
        if read_references(request) != inputs:
            raise ValueError(f"Inputs changed for {name}. Use a new run ID")
        if completed.exists():
            return read_references(completed)
    elif completed.exists():
        raise ValueError(f"Cannot reuse {name} without its inputs.json")
    else:
        write_references(request, inputs)
    print(f"reconstruct: {name}", flush=True)
    result = read_references(command(request))
    write_references(completed, result)
    return result


def bind_reconstruction(
    root: Path,
    directory: Path,
    refit_control_programs: bool,
    settings: ReconstructionConfig = ReconstructionConfig(),
) -> None:
    """Prevent a resumed build from mixing source revisions or control banks."""
    configuration = {
        str(path.relative_to(root)): json.loads(path.read_bytes())
        for path in sorted((root / "configs").rglob("*.json"))
    }
    configuration["refit_control_programs"] = refit_control_programs
    configuration["reconstruction"] = settings.model_dump(mode="json")
    configuration["source_commit"] = read_source(root).commit
    configuration["uv_lock_sha256"] = sha256_file(root / "uv.lock")
    bound = directory / "configuration.json"
    if not bound.exists() and (
        any(directory.glob("*/inputs.json")) or any(directory.glob("*/outputs.json"))
    ):
        raise ValueError(
            "Missing configuration for saved reconstruction. Use a new run ID"
        )
    if bound.exists() and json.loads(bound.read_bytes()) != configuration:
        raise ValueError("Reconstruction settings changed; use a new run ID")
    write_json_atomic(bound, configuration)


def _foundation(root: Path, run_id: str, _request: Path) -> Path:
    """Acquire the atlas, panels and annotations before any program is fitted."""
    from rico.commands import rebuild_source_foundation

    return rebuild_source_foundation.execute(
        root,
        run_id + "_foundation",
        source_catalog=Path("configs/priors/source_catalog.json"),
        uniprot_pins=Path("configs/priors/uniprot_feature_sources.json"),
    )


def _recover(root: Path, group: str, _request: Path) -> Path:
    """Resolve the historical provider receipts pinned in the run configuration."""
    return recover_model_sources.execute(root, group)


def build_inputs(
    root: Path,
    run_id: str,
    *,
    models: tuple[ModelName, ...] = ("mil", "hopfield"),
    refit_control_programs: bool = False,
    settings: ReconstructionConfig = ReconstructionConfig(),
) -> dict[str, Path]:
    """Fit gene coordinates and the response dictionary once for the requested datasets."""
    # Prediction and CPU scoring need no atlas or control fitting modules.
    from rico.commands import (
        rebuild_control_programs,
        rebuild_family,
        rebuild_response_sources,
    )

    directory = root / "experiments" / run_id / "records" / "reconstruction"
    bind_reconstruction(root, directory, refit_control_programs, settings)
    foundation = step(directory, "foundation", {}, partial(_foundation, root, run_id))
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
            partial(rebuild_control_programs.execute, root),
        )
    else:
        bank = step(
            directory,
            "saved_control_programs",
            {},
            partial(_recover, root, "control-programs"),
        )
    bank_path = directory / "control_program_sources.json"
    write_references(bank_path, bank)
    response = step(
        directory,
        "response",
        {**foundation, **bank},
        partial(
            rebuild_response_sources.execute,
            root,
            source_artifacts=bank_path,
            settings=settings,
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
            "memberships": foundation["build_gene_annotations/memberships"],
            "annotation_metadata": foundation["build_gene_annotations/metadata"],
            "response_geometry": geometry,
            "partitions": partitions,
        },
        partial(rebuild_family.execute, root, penalty=settings.family_penalty),
    )
    from rico.commands import (
        rebuild_control,
        rebuild_hopfield_dictionary,
        rebuild_hopfield_inputs,
        rebuild_interactions,
    )

    physical_sources = step(
        directory, "interaction_sources", {}, partial(_recover, root, "interactions")
    )
    physical_sources.update(catalog=catalog, request_manifest=request)
    physical = step(
        directory,
        "physical_interactions",
        physical_sources,
        partial(rebuild_interactions.execute, root),
    )
    hgnc = foundation["download_hgnc_complete_set/source"]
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
            "gene_annotations": foundation["build_gene_annotations/memberships"],
        },
        partial(
            rebuild_control.execute,
            root,
            predictor=settings.predictor,
            experiment_id=(
                "model_control_no_joung_source_rebuild"
                if settings == ReconstructionConfig()
                else run_id + "_control"
            ),
        ),
    )
    dictionary = step(
        directory,
        "dictionary",
        {
            "population_responses": populations,
            "partitions": partitions,
        },
        partial(rebuild_hopfield_dictionary.execute, root, config=settings.dictionary),
    )
    shared = {
        "catalog": catalog,
        "partitions": partitions,
        "population_responses": populations,
        "family": family["family"],
        "dictionary": dictionary["dictionary"],
        "control_components": control[settings.correction],
    }
    shared.update(
        benchmark_split=response["build_benchmark_truth/split"],
        benchmark_truth=response["build_benchmark_truth/truth"],
    )
    result: dict[str, Path] = {}
    if "hopfield" in models:
        hopfield = step(
            directory,
            "hopfield",
            shared,
            partial(rebuild_hopfield_inputs.execute, root),
        )
        result["hopfield"] = directory / "hopfield_model_inputs.json"
        write_references(result["hopfield"], hopfield)
    if "mil" not in models:
        return result
    from rico.commands import (
        rebuild_mil_depmap,
        rebuild_mil_genept,
        rebuild_mil_inputs,
        rebuild_mil_interaction,
        rebuild_mil_process,
        rebuild_mil_regulation,
        rebuild_mil_regulatory_evidence,
    )

    identity_inputs = {"catalog": catalog, "partitions": partitions}
    string = step(
        directory,
        "string",
        identity_inputs,
        partial(rebuild_mil_interaction.execute, root),
    )
    genept = step(
        directory,
        "genept",
        identity_inputs,
        partial(rebuild_mil_genept.execute, root),
    )
    depmap = step(
        directory,
        "depmap",
        {"catalog": catalog},
        partial(rebuild_mil_depmap.execute, root),
    )
    process = step(
        directory,
        "process",
        {
            **identity_inputs,
            "hgnc": hgnc,
            "corum": physical_sources["corum"],
        },
        partial(rebuild_mil_process.execute, root),
    )
    regulation = step(
        directory,
        "regulation",
        step(
            directory, "regulation_sources", {}, partial(_recover, root, "regulation")
        ),
        partial(rebuild_mil_regulation.execute, root),
    )
    regulatory = step(
        directory,
        "regulatory",
        {
            **identity_inputs,
            "hgnc": hgnc,
        },
        partial(rebuild_mil_regulatory_evidence.execute, root),
    )
    mil = step(
        directory,
        "mil",
        {
            **shared,
            "response_geometry": geometry,
            "cell_pool": response["fit_response_geometry/cell_pool"],
            "interaction_features": string["interaction_features"],
            "genept": genept["genept"],
            "depmap": depmap["depmap"],
            "process": process["process_exposures"],
            "regulatory": regulatory["regulatory_assets"],
            **regulation,
        },
        partial(rebuild_mil_inputs.execute, root),
    )
    result["mil"] = directory / "mil_model_inputs.json"
    write_references(result["mil"], mil)
    return result
