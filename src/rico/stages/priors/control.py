"""Persist separate control Family coordinates and control-cluster predictions."""

from __future__ import annotations

import json

from viper.config import BuildConfig
from viper.stages import StageContext, build, embed

from rico.domain.control import (
    ControlPredictorConfig,
    build_control_prediction,
    write_control_prediction,
)
from rico.domain.control_predictor import (
    build_control_components,
    build_control_shift_baselines,
)
from rico.domain.control_programs import write_deterministic_npz
from rico.domain.control_state import PerturbationSplitOrder
from rico.domain.mil.serialization import save_tensor_file
from rico.priors.control import CONTROL_PRIOR_PENALTIES, fit_control_family


@build(config=BuildConfig)
def control_family(context: StageContext[BuildConfig]) -> None:
    """Regress FIT response coordinates on annotations, interactions and protein complexes."""
    arrays, receipt = fit_control_family(
        catalog_path=context.input_file("catalog"),
        main_family=context.input_file("main_family"),
        geometry=context.input_file("response_geometry"),
        partitions=PerturbationSplitOrder.model_validate_json(
            context.input_file("partitions").read_bytes()
        ),
        priors={name: context.input_file(name) for name in CONTROL_PRIOR_PENALTIES},
        device="cuda",
    )
    write_deterministic_npz(context.outputs["family"], **arrays)
    context.outputs["metadata"].write_text(json.dumps(receipt, indent=2) + "\n")


@embed(config=ControlPredictorConfig)
def control_distribution(context: StageContext[ControlPredictorConfig]) -> None:
    """Cluster FIT cell coefficients and select the cluster predictor by TUNE KL divergence."""
    result = build_control_prediction(
        control_state=context.input_file("control_state"),
        perturbation_splits=context.input_file("partitions"),
        family=context.input_file("family"),
        config=context.config,
    )
    write_control_prediction(
        context.outputs["predictions"], context.outputs["metadata"], result
    )


@build(config=BuildConfig)
def control_shifts(context: StageContext[BuildConfig]) -> None:
    """Estimate the change in gene expression associated with each predicted control state."""
    result = build_control_components(
        family=context.input_file("family"),
        distribution=context.input_file("distribution"),
        populations=context.input_file("population_responses"),
        partitions=PerturbationSplitOrder.model_validate_json(
            context.input_file("partitions").read_bytes()
        ),
        device="cuda",
    )
    save_tensor_file(context.outputs["control_components"], result)


@build(config=BuildConfig)
def control_shift_baselines(context: StageContext[BuildConfig]) -> None:
    """Persist direct ridge and zero corrections with identical control conditioning."""
    result = build_control_shift_baselines(
        components=context.input_file("control_components"),
        family=context.input_file("family"),
        populations=context.input_file("population_responses"),
        partitions=PerturbationSplitOrder.model_validate_json(
            context.input_file("partitions").read_bytes()
        ),
        device="cuda",
    )
    for name, values in result.items():
        save_tensor_file(context.outputs[name], values)
