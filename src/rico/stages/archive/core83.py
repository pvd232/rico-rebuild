"""Expose exact v1938 core83 reconstruction as one VIPER Build stage."""

from viper.stages import StageContext, build

from rico.config import Core83Config
from rico.domain.archive.core83 import build_core83, write_core83


@build(config=Core83Config)
def core83(context: StageContext[Core83Config]) -> None:
    """Build core83 from source-derived control coefficients and ctrl19 rows."""
    result = build_core83(
        response_target_base=context.inputs["response_target_base"],
        response_target_base_metadata=context.inputs["response_target_base_metadata"],
        ctrl19_holdout=context.inputs["ctrl19_holdout"],
        ctrl19_holdout_metadata=context.inputs["ctrl19_holdout_metadata"],
        config=context.config,
    )
    write_core83(
        context.outputs["core83"],
        context.outputs["core83_metadata"],
        result,
    )
