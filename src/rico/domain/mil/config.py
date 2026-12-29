"""MIL model configuration and component compatibility rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, isfinite
from typing import Literal

KeySource = Literal["alternating", "frozen", "anchors", "direct"]
ProcessRouting = Literal["fixed", "relative", "historical_sigmoid"]
ProcessRepresentation = Literal["grouped", "identity"]
IdentityEncoder = Literal["prepared_family", "learned_g"]


@dataclass(frozen=True)
class ModelConfig:
    """Configure query priors, response graphs, and program decoding."""

    initialization: str = "response_only"
    program_fields: int = 1
    program_routing: ProcessRouting = "fixed"
    process_fallback: str = "pooled"
    process_representation: ProcessRepresentation = "grouped"
    propagation_alpha: float = 0.5
    ag_context: str = "affine"
    loading_conditioner: str = "off"
    program_enabled: bool = True
    go_prototype: bool = False
    heterograph_enabled: bool = True
    identity_encoder: str = "prepared_family"
    corum_annotation: str = "off"
    graph_annotation: str = "off"
    unified_width: int = 0
    interaction_bypass: str = "off"
    proxy_mode: str = "off"
    annotation_trainable: bool = True
    annotation_mode: str = "graph"
    key_source: KeySource = "alternating"

    @property
    def uses_teacher(self) -> bool:
        return self.key_source in ("alternating", "frozen")

    def __post_init__(self) -> None:
        """Read the feature name stored in published checkpoints."""
        if self.key_source not in ("alternating", "frozen", "anchors", "direct"):
            raise ValueError("Unknown coefficient source")
        if self.identity_encoder == "prepared_family64":
            object.__setattr__(self, "identity_encoder", "prepared_family")

    def validate(self, rank: int = 32, depth: int = 0) -> None:
        """Require the current response graph and direct pooled program architecture."""
        if rank <= 0 or self.ag_context != "affine":
            raise ValueError("Invalid program rank or regulatory context")
        if self.program_fields not in (1, 6):
            raise ValueError("Process readout requires one or six fields")
        if self.program_routing not in ("fixed", "relative", "historical_sigmoid"):
            raise ValueError("Unknown process routing")
        if self.program_fields == 1 and self.program_routing != "fixed":
            raise ValueError("Adaptive process routing requires six fields")
        if self.program_fields == 6 and rank != 32:
            raise ValueError("P7 uses rank 32 per source")
        if not self.program_enabled and (
            self.program_fields != 6 or self.program_routing != "fixed"
        ):
            raise ValueError("Locked-zero process control requires fixed six-field P7")
        if self.go_prototype and (
            self.process_representation != "identity"
            or self.program_fields != 6
            or self.program_routing != "fixed"
            or depth
            or not self.program_enabled
        ):
            raise ValueError("GO prototypes require enabled fixed individual-state P7")
        self._validate_process(depth)
        if self.identity_encoder not in ("prepared_family", "learned_g"):
            raise ValueError("Unknown identity encoder")
        if (
            replace(
                self,
                key_source="alternating",
                program_fields=1,
                program_routing="fixed",
                process_representation="grouped",
                propagation_alpha=0.5,
                identity_encoder="prepared_family",
                program_enabled=True,
                go_prototype=False,
            )
            != ModelConfig()
        ):
            raise ValueError("Only the current MIL architecture is supported")

    def _validate_process(self, depth: int) -> None:
        """Restrict the new representation and causal path to fixed six-field P7."""
        if self.process_representation not in ("grouped", "identity"):
            raise ValueError("Unknown process representation")
        if depth not in (0, 1, 2) or not 0 <= self.propagation_alpha <= 1:
            raise ValueError(
                "Process propagation requires depth 0–2 and alpha in [0, 1]"
            )
        if (self.process_representation == "identity" or depth > 0) and (
            self.program_fields != 6 or self.program_routing != "fixed"
        ):
            raise ValueError(
                "Identity and causal propagation require fixed six-field P7"
            )
        if depth > 0 and self.process_representation != "identity":
            raise ValueError("Causal propagation requires distinct process identities")


@dataclass(frozen=True)
class ResponseProxy:
    """Estimate missing gene responses from nearby FIT perturbations.

    Neighbors are ranked by Family cosine similarity. The softmax temperature
    sets their relative weight. During training, hide at least the stated
    fraction of FIT perturbations, including every query in the minibatch.
    """

    neighbors: int = 16
    temperature: float = 0.18
    hidden_fraction: float = 0.2

    def __post_init__(self) -> None:
        """Ensure that the weighted average has eligible inputs."""
        if (
            self.neighbors < 1
            or self.temperature <= 0
            or not isfinite(self.temperature)
        ):
            raise ValueError("Proxy count and temperature must be positive")
        if not 0 <= self.hidden_fraction < 1:
            raise ValueError("Hidden fraction must be in [0, 1)")

    def check_batch(self, fit_rows: int, batch_size: int) -> None:
        """A masked batch must retain enough measured neighbors for every gene."""
        hidden = max(batch_size, ceil(self.hidden_fraction * fit_rows))
        if fit_rows - hidden < self.neighbors:
            raise ValueError(
                "Too few visible FIT responses for the requested proxy neighbors"
            )

    @property
    def candidates(self) -> int:
        """Reserve an extra match in case the query itself ranks in the top k."""
        return self.neighbors + 1
