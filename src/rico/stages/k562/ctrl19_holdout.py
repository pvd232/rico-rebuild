"""Expose held-out ctrl19 prediction as one VIPER stage."""

from viper.stages import StageContext, embed

from rico.domain.k562.ctrl19_holdout import (
    Ctrl19HoldoutConfig,
    build_ctrl19_holdout,
    write_ctrl19_holdout,
)


@embed(config=Ctrl19HoldoutConfig)
def ctrl19_holdout(context: StageContext[Ctrl19HoldoutConfig]) -> None:
    result = build_ctrl19_holdout(
        control_state=context.inputs["control_state"],
        perturbation_splits=context.inputs["perturbation_splits"],
        family64=context.inputs["family64"],
        config=context.config,
    )
    write_ctrl19_holdout(
        context.outputs["ctrl19_holdout"],
        context.outputs["ctrl19_holdout_metadata"],
        result,
    )
