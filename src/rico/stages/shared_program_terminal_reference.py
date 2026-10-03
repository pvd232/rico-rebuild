"""Explicit VIPER entry points for the historical-initialization control.

The control's source modules load during stage startup, before declared-file
observation begins. The production stage retains its independent import path.
"""
from viper.stages import StageContext, train, eval
from rico.domain.shared_program.experimental.terminal_reference import terminal_reference
from rico.stages.shared_program import (
    SharedProgramTrainConfig, ResponseEvalConfig,
    train_shared_program, evaluate_response,
)

# Expose the control constructor as part of this module's explicit interface.
__all__ = ['terminal_reference', 'train_terminal_reference', 'evaluate_terminal_reference']


@train(config=SharedProgramTrainConfig)
def train_terminal_reference(context: StageContext[SharedProgramTrainConfig]) -> None:
    """Train the declared control with its constructor loaded at startup."""
    if context.config.initialization != 'terminal_reference':
        raise ValueError('The terminal-reference stage requires its control configuration')
    train_shared_program(context)


@eval(config=ResponseEvalConfig)
def evaluate_terminal_reference(context: StageContext[ResponseEvalConfig]) -> None:
    """Replay the control through the same startup-loaded constructor."""
    evaluate_response(context)
