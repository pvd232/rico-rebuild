"""Restore v2 Appendix B.3's semantic decoder input without altering initial predictions.

Both controlled arms have identical parameter shapes. The null arm zeroes only
this extra input; the enabled arm supplies the same projected semantics already
used by selection. Alignment still acts solely on the original selected context.
"""

from pathlib import Path
from typing import Any

import torch
from torch import nn

from tools.paper_reproduction.selector_experiment.diagnostics import load_parent
from tools.paper_reproduction.selector_experiment.model import SelectorModel
from tools.paper_reproduction.v1_fidelity.model import ModelConfig


class SemanticDecoderModel(SelectorModel):
    """Use concatenated context and semantic input at the decoder, not at alignment."""

    def __init__(self, edge, nodes, semantics, genes, config, enabled):
        super().__init__(edge, nodes, semantics, genes, config, "hard_gumbel", 123460)
        self.semantic_decoder_enabled = bool(enabled)
        old = self.decoder[0]
        expanded = nn.Linear(
            old.in_features + config.latent_dim,
            old.out_features,
            device=old.weight.device,
            dtype=old.weight.dtype,
        )
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, : old.in_features].copy_(old.weight)
            expanded.bias.copy_(old.bias)
        self.decoder[0] = expanded

    def components(self, ids, nodes, noise=None, force_noise=False, pooling=None):
        """Retain alignment context while making the decoder's semantic path explicit."""
        extra = super().components(ids, nodes, noise, force_noise, pooling)
        extra["alignment_context"] = extra["context"]
        semantic = self.semantic_projection(self.semantics[ids])
        if not self.semantic_decoder_enabled:
            semantic = torch.zeros_like(semantic)
        extra["context"] = torch.cat((extra["alignment_context"], semantic), dim=-1)
        return extra

    def loss(self, prediction, truth, control, deg, extra, huber_delta):
        """Align only selected-node context; decoder semantics are not an alignment shortcut."""
        alignment_extra = dict(extra)
        alignment_extra["context"] = extra["alignment_context"]
        return super().loss(
            prediction, truth, control, deg, alignment_extra, huber_delta
        )


def load_semantic_parent(path: Path, data: dict[str, Any], enabled: bool):
    """Copy every original learned value and append only zero decoder weights."""
    parent, saved = load_parent(path, data)
    config = ModelConfig(**saved["config"]["model"])
    model = SemanticDecoderModel(
        data["edge"].cuda(),
        data["metadata"]["graph_nodes"],
        data["semantics"].cuda(),
        len(data["metadata"]["genes"]),
        config,
        enabled,
    ).cuda()
    values = dict(saved["model"])
    old = values["decoder.0.weight"]
    values["decoder.0.weight"] = torch.cat(
        (old, old.new_zeros(old.shape[0], config.latent_dim)), dim=1
    )
    model.load_state_dict(values, strict=True)
    model.eval()
    # A fixed deterministic predictor input proves an initially non-disruptive extension.
    with torch.no_grad():
        dataset = data["datasets"]["train"]
        ids = dataset["node"][:16].cuda()
        controls = dataset["controls"][dataset["control_index"][:16]].cuda()
        original, _ = parent(controls, ids)
        extended, _ = model(controls, ids)
        torch.testing.assert_close(original, extended, rtol=1e-5, atol=1e-5)
    del parent
    return model, saved
