"""Structural boundaries of the versioned, worker-generated model."""

from collections.abc import Iterator
from typing import Any, Protocol

from torch import Tensor, nn


class Student(Protocol):
    core: Any
    log_temperature: Tensor

    def retrieve(self, *args: object) -> tuple[Tensor, Tensor]: ...
    def embed(self, q: Tensor, x: Tensor) -> Tensor: ...

    step_x: Tensor
    step_weight: nn.Parameter
    inactive_rows: Tensor

    def state_dict(self) -> dict[str, Tensor]: ...
    def named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]: ...
    def query(self, identity: Tensor, graph: object) -> Tensor: ...


class Environment(Protocol):
    episodes: Any
    keys: Tensor
    targets: dict[str, Tensor]
    context: dict[str, Any]
