"""Type the scalar observations passed from a training loop to its caller."""

from typing import Protocol

from torch import Tensor


class LogScalar(Protocol):
    """Record an observed value at its epoch and optimizer step.

    Training supplies a detached scalar loss or a TUNE score. The caller owns
    persistence. The optimizer never uses the recorder's return value.
    """

    def __call__(
        self, value: Tensor | float, /, *, epoch: int, step: int
    ) -> object: ...
