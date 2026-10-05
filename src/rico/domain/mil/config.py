"""MIL model configuration and component compatibility rules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configure query priors, response graphs, and program decoding."""

    initialization: str = "response_only"
    program_fields: int = 1
    process_fallback: str = "pooled"
    ag_context: str = "affine"
    loading_conditioner: str = "off"
    program_enabled: bool = True
    heterograph_enabled: bool = True
    identity_encoder: str = "prepared_family64"
    corum_annotation: str = "off"
    graph_annotation: str = "off"
    unified_width: int = 0
    interaction_bypass: str = "off"
    proxy_mode: str = "off"
    annotation_trainable: bool = True
    annotation_mode: str = "graph"

    def validate(self, rank: int = 32) -> None:
        """Require the current response graph and direct pooled program architecture."""
        if rank <= 0 or self.ag_context != "affine":
            raise ValueError("Invalid program rank or regulatory context")
        if self != ModelConfig(ag_context=self.ag_context):
            raise ValueError("Only the current MIL architecture is supported")
