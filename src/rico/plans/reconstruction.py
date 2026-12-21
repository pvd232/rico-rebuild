"""Trace both predictors back to the K562 atlas, gene annotations and control programs."""

from collections.abc import Mapping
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
from viper.authoring import (
    ExperimentDraft,
    StageDraft,
    StageInputDraft,
    experiment,
    replicate,
    stage,
    variant,
)

from rico.config import ResponseProgramBankConfig, ResponseSettings
from rico.domain.control import ControlPredictorConfig
from rico.domain.control_state import PerturbationSplitOrder
from rico.plans.control_programs import control_program_stages
from rico.plans.hopfield_sources import declare_hopfield_source_pipeline
from rico.plans.mil import artifact
from rico.plans.mil_sources import declare_mil_source_pipeline
from rico.plans.model_inputs import ModelName
from rico.plans.priors.control import declare_control_reconstruction
from rico.plans.priors.family import declare_family_fit
from rico.plans.priors.interactions import interaction_stages
from rico.plans.response_sources import declare_response_source_pipeline
from rico.priors.supervised_family import BASE_RIDGE
from rico.stages.hopfield.sources import response_dictionary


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


def archive_groups(
    models: tuple[ModelName, ...], settings: ReconstructionConfig, refit: bool
) -> tuple[str, ...]:
    """MIL conditions on predicted cell states even when the expression shift is zero."""
    groups: list[str] = [] if refit else ["control-programs"]
    if "mil" in models or settings.correction != "zero":
        groups.append("interactions")
    if "mil" in models:
        groups.append("regulation")
    return tuple(groups)


def declare_reconstruction(
    root: Path,
    experiment_id: str,
    models: tuple[ModelName, ...],
    settings: ReconstructionConfig,
    archives: Mapping[str, StageDraft],
    *,
    refit: bool,
) -> ExperimentDraft:
    """Build the requested datasets in one graph. HOLD truth has no training consumers."""
    # The download declarations inspect the local aria2c executable. Prediction
    # and CPU scoring only read saved tensors and need no download program.
    from rico.plans.source_foundation import declare_source_foundation

    if set(archives) != set(archive_groups(models, settings, refit)):
        raise ValueError("Missing or unexpected archived sources")
    foundation = declare_source_foundation(
        source_catalog=root / "configs/priors/source_catalog.json",
        uniprot_pins=root / "configs/priors/uniprot_feature_sources.json",
    )
    stages = [*archives.values(), *foundation.values()]
    slim = foundation["build_slim_atlas"].outputs["slim_atlas"]
    panels = foundation["build_gene_panels"].outputs
    if refit:
        residuals, bank = control_program_stages(slim, panels["control_program_panel"])
        stages.extend((residuals, bank))
    else:
        bank = archives["control-programs"]

    response = declare_response_source_pipeline(
        settings=settings,
        raw_atlas=foundation["download_k562_gwps"].outputs["raw_atlas"],
        slim_atlas=slim,
        response_program_panel=panels["response_program_panel"],
        control_program_bank=bank.outputs["control_program_bank"],
        control_program_bank_metadata=bank.outputs["control_program_bank_metadata"],
        partitions=PerturbationSplitOrder.model_validate_json(
            (root / "configs/inputs/model_partition.json").read_bytes()
        ),
    )
    stages.extend(response.values())
    catalog_outputs = foundation["build_k562_gene_catalog"].outputs
    catalog = catalog_outputs["gene_catalog"]
    annotations = foundation["build_gene_annotations"].outputs
    partitions = response["build_perturbation_splits"].outputs["perturbation_splits"]
    geometry = response["fit_response_geometry"].outputs
    populations = response["build_response_populations"].outputs["population_responses"]
    family = declare_family_fit(
        {
            "catalog": catalog,
            "memberships": annotations["memberships"],
            "annotation_metadata": annotations["metadata"],
            "partitions": partitions,
            "response_geometry": geometry["response_geometry"],
        },
        device="cuda",
        penalty=settings.family_penalty,
    )
    dictionary = stage(
        response_dictionary,
        stage_id="fit_hopfield_dictionary",
        config=settings.dictionary,
        inputs={"population_responses": populations, "partitions": partitions},
        outputs={"dictionary": artifact("responses/dictionary.pt", "validation")},
        input_roots="download",
        reuse="verified",
    )
    stages.extend((family, dictionary))
    shared: dict[str, StageInputDraft] = {
        "catalog": catalog,
        "partitions": partitions,
        "population_responses": populations,
        "family": family.outputs["family"],
        "dictionary": dictionary.outputs["dictionary"],
    }
    if "interactions" in archives:
        physical = interaction_stages(
            root,
            {
                **archives["interactions"].outputs,
                "catalog": catalog,
                "request_manifest": catalog_outputs["uniprot_request_manifest"],
            },
        )
        stages.extend(physical)
        _, spectral, complexes = physical
        controls = declare_control_reconstruction(
            {
                "catalog": catalog,
                "partitions": partitions,
                "gene_annotations": annotations["memberships"],
                "main_family": family.outputs["family"],
                "response_geometry": geometry["response_geometry"],
                "ppi_spectral": spectral.outputs["ppi_spectral"],
                "corum": complexes.outputs["corum"],
                "control_state": response["build_control_state_projection"].outputs[
                    "control_state"
                ],
                "population_responses": populations,
            },
            predictor=settings.predictor,
        )
        *predictors, shifts, baselines = controls
        stages.extend((*predictors, shifts))
        if settings.correction == "control_components":
            shared["control_components"] = shifts.outputs["control_components"]
        else:
            stages.append(baselines)
            shared["control_components"] = baselines.outputs[settings.correction]

    if "hopfield" in models:
        # MIL conditions on control state even when neither model adds a shift.
        hopfield_inputs = shared.copy()
        zero_shift = settings.correction == "zero"
        if zero_shift:
            hopfield_inputs.pop("control_components", None)
        (hopfield,) = declare_hopfield_source_pipeline(
            hopfield_inputs, rebuild_truth=False, zero_shift=zero_shift
        )
        stages.append(hopfield)
    if "mil" in models:
        from rico.plans.priors.mil import mil_priors

        priors, features = mil_priors(
            root,
            catalog=catalog,
            partitions=partitions,
            hgnc=foundation["download_hgnc_complete_set"].outputs["source"],
            corum=archives["interactions"].outputs["corum"],
            regulation=archives["regulation"].outputs,
        )
        stages.extend(priors)
        stages.append(
            declare_mil_source_pipeline(
                {
                    **shared,
                    **features,
                    "response_geometry": geometry["response_geometry"],
                    "cell_pool": geometry["cell_pool"],
                }
            )
        )
    estimator = stages[-1].outputs["response_data" if "mil" in models else "responses"]
    return experiment(
        experiment_id=experiment_id,
        variants=(variant("canonical", stages=tuple(stages), estimator=estimator),),
        replicates=(replicate(seed=0),),
    )
