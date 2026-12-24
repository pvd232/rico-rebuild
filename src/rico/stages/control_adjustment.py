"""Recover a checked control transform from existing native artifacts."""

from viper.config import BuildConfig
from viper.stages import StageContext, build

from rico.domain.control_adjustment import recover_control_covariate_transform
from rico.domain.control_programs import (
    _load_control_residual_source,
    load_control_residuals,
)
from rico.domain.gene_panels import ControlProgramPanel
from rico.files import write_bytes_atomic
from rico.serialization import model_json_bytes


@build(config=BuildConfig)
def recover_control_adjustment(context: StageContext[BuildConfig]) -> None:
    """Recover standardization statistics and verify the original control residuals."""
    panel = ControlProgramPanel.model_validate_json(
        context.input_file("panel").read_bytes()
    )
    residuals = load_control_residuals(
        context.input_file("residuals"), context.input_file("metadata"), panel
    )
    source = _load_control_residual_source(
        context.input_file("slim_atlas"), panel, panel.control_label
    )
    record = recover_control_covariate_transform(source, residuals)
    write_bytes_atomic(context.outputs["transform"], model_json_bytes(record))
