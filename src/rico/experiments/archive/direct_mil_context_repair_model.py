"""Opt-in context repairs and full-vector AG initialization of the frozen model.

The immutable sparse-heterogeneous implementation remains the comparison.
Disabling Gumbel noise changes only selection sampling: hard forward masks,
straight-through gradients, training checkpointing, and graph dropout remain.
Freezing the response map uses its original paired-seed initialization, never a
learned checkpoint matrix. Full AG changes only the four feature projections;
all shared parameters and the post-reference RNG state remain exactly paired.
These are explicit diagnostic adaptations, not claimed AdaPert defaults.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

try:
    frozen = importlib.import_module("rico.experiments.archive.direct_mil_sparse_hetero_model")
except ModuleNotFoundError as error:
    if error.name not in {"rico", "rico.experiments", "rico.experiments.archive.direct_mil_sparse_hetero_model"}:
        raise
    # Allows the same committed source to run its standalone CPU self-test.
    import direct_mil_sparse_hetero_model as frozen


FROZEN_MODEL_SHA256 = "0b03b92cbc7760329e96645ef423311b4d2197c836374fedd1169c4b50edd007"
# The immutable Model sorts modality names. Four 32-D outputs plus four
# presence flags preserve the original fusion width and ordering convention.
AG_BLOCK_DIMS = {
    "alphagenome_atac": 16384,
    "alphagenome_histone": 1280,
    "alphagenome_rna": 81920,
    "alphagenome_tf": 39168,
}
RAW_BLOCK_NAMES = frozenset(("raw_gene_family", "raw_ppi", "raw_grn", "raw_corum"))


def verify_frozen_source() -> None:
    actual = hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest()
    if actual != FROZEN_MODEL_SHA256:
        raise RuntimeError("Immutable sparse-heterogeneous model source changed")


class SemanticContext(frozen.SemanticContext):
    """An explicit sampling switch with identical state-dict parameter names."""

    def __init__(self, hidden, chunk_size=64, *, sampler_noise_enabled=True):
        if not isinstance(sampler_noise_enabled, bool):
            raise TypeError("sampler_noise_enabled must be an explicit bool")
        super().__init__(hidden, chunk_size=chunk_size)
        self.sampler_noise_enabled = sampler_noise_enabled

    def forward(self, node, genept, query_indices, sparse, sampler_generator=None):
        if self.sampler_noise_enabled:
            # Exact original code path, including noise, checkpointing and RNG.
            return super().forward(node, genept, query_indices, sparse, sampler_generator)
        structural = self.node_norm(self.node_projection(node))
        text = genept[query_indices]
        present = text.abs().sum(1, keepdim=True) > 0
        semantic = self.query_norm(self.query_projection(torch.cat((text, present.to(text.dtype)), 1)))
        noise = node.new_zeros((len(query_indices), len(node)))
        chunks = []
        for start in range(0, len(query_indices), self.chunk_size):
            args = (node, structural, semantic[start:start + self.chunk_size],
                    noise[start:start + self.chunk_size], sparse)
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(self._chunk, *args, use_reentrant=False, preserve_rng_state=True))
            else:
                chunks.append(self._chunk(*args))
        pooled, probability, counts, fallback = (torch.cat([part[i] for part in chunks], 0) for i in range(4))
        return self.pool_norm(pooled), probability, counts, fallback


def _install_selector(model, *, sampler_noise_enabled):
    """Replace only the module type; preserve all seeded weights and RNG."""
    original = model.context_selector
    # Model construction occurs on CPU, so this temporary constructor consumes
    # only CPU RNG. No CUDA state is initialized, consumed or reseeded here.
    if original.node_projection.weight.device.type != "cpu":
        raise ValueError("Install the selector before moving the fresh model to a device")
    with torch.random.fork_rng(devices=[]):
        replacement = SemanticContext(
            original.node_projection.in_features,
            chunk_size=original.chunk_size,
            sampler_noise_enabled=sampler_noise_enabled,
        )
    replacement.load_state_dict(original.state_dict(), strict=True)
    replacement.temperature = original.temperature
    replacement.train(original.training)
    model.context_selector = replacement


def _seed_reference(seed):
    """Exactly the frozen harness seed policy, before reference construction."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")


def initialize(seed, raw_block_dims, *, node_initializer="raw", sampler_noise_enabled=True,
               freeze_delta_projection=False, device="cpu", hidden=128, layers=4,
               heads=2, dropout=.2):
    """Create a fresh paired model; callers must persist these explicit options.

    Raw feature dimensions are mandatory even for AG: they determine the exact
    original RNG consumption and initial shared weights. This function does not
    accept a checkpoint. A frozen response map is therefore the original random
    map, not the degenerate response map from an earlier learned checkpoint.

    Options are ordinary Python configuration, not state-dict tensors. Reloads
    must call initialize with the saved repair_config before loading weights.
    """
    verify_frozen_source()
    if set(raw_block_dims) != RAW_BLOCK_NAMES:
        raise ValueError("Exactly the four original raw feature dimensions are required")
    if any(not isinstance(d, int) or d < 1 for d in raw_block_dims.values()):
        raise ValueError("Feature widths must be positive Python integers")
    if node_initializer not in {"raw", "alphagenome"}:
        raise ValueError("node_initializer must be raw or alphagenome")
    if not isinstance(sampler_noise_enabled, bool) or not isinstance(freeze_delta_projection, bool):
        raise TypeError("Repair switches must be explicit bools")
    _seed_reference(int(seed) + 23)
    architecture = dict(hidden=hidden, layers=layers, heads=heads, dropout=dropout)
    # Match the immutable initializer, including the order of every draw.
    reference = frozen.Model(dict(raw_block_dims), **architecture)
    if node_initializer == "raw":
        model = reference
    else:
        # All constructors below operate on CPU. Restoring CPU RNG leaves the
        # model in the exact same downstream random state as the raw reference.
        with torch.random.fork_rng(devices=[]):
            model = frozen.Model(dict(AG_BLOCK_DIMS), **architecture)
            reference_state = reference.state_dict()
            target_state = model.state_dict()
            shared_names = {name for name in reference_state if not name.startswith("blocks.")}
            target_shared = {name for name in target_state if not name.startswith("blocks.")}
            if shared_names != target_shared:
                raise RuntimeError("AG model changed the shared state schema")
            for name in shared_names:
                if reference_state[name].shape != target_state[name].shape:
                    raise RuntimeError("AG model changed shared tensor shape: " + name)
                target_state[name] = reference_state[name].clone()
            model.load_state_dict(target_state, strict=True)
            if any(not torch.equal(model.state_dict()[name], reference_state[name]) for name in shared_names):
                raise RuntimeError("AG shared parameter copy was not exact")
    _install_selector(model, sampler_noise_enabled=sampler_noise_enabled)
    if freeze_delta_projection:
        # Fresh reference, created above at seed+23; never a saved learned A.
        with torch.no_grad():
            model.delta_projection.weight.copy_(reference.delta_projection.weight)
        model.delta_projection.requires_grad_(False)
    model.repair_config = {
        "seed": int(seed), "reference_seed": int(seed) + 23,
        "raw_block_dims": dict(raw_block_dims), "node_initializer": node_initializer,
        "sampler_noise_enabled": sampler_noise_enabled,
        "freeze_delta_projection": freeze_delta_projection,
        "architecture": architecture, "frozen_model_sha256": FROZEN_MODEL_SHA256,
        "modality_order": list(model.modalities),
    }
    return model.to(device)


def _assert_same_state(a, b, *, shared_only=False):
    left, right = a.state_dict(), b.state_dict()
    names = set(left)
    if shared_only:
        names = {name for name in names if not name.startswith("blocks.")}
        assert names == {name for name in right if not name.startswith("blocks.")}
    else:
        assert names == set(right)
    for name in names:
        assert torch.equal(left[name], right[name]), "State mismatch: " + name
    return len(names)


def self_test():
    """CPU causal checks of parity, sampling, fixed targets and AG pairing."""
    verify_frozen_source()
    torch.set_num_threads(1)
    seed, n, hidden = 492, 7, 8
    dimensions = {"raw_gene_family": 5, "raw_ppi": 4, "raw_grn": 3, "raw_corum": 2}
    architecture = dict(hidden=hidden, layers=2, heads=2, dropout=.2)
    _seed_reference(seed + 23)
    original = frozen.Model(dimensions, **architecture)
    original_rng = torch.get_rng_state().clone()
    repaired = initialize(seed, dimensions, **architecture)
    parity_state_count = _assert_same_state(original, repaired)
    assert torch.equal(original_rng, torch.get_rng_state()), "Baseline constructor changed RNG"

    fixture = torch.Generator().manual_seed(817)
    blocks = {name: torch.randn(n, d, generator=fixture) for name, d in dimensions.items()}
    masks = {name: torch.ones(n, dtype=torch.bool) for name in dimensions}
    text = torch.randn(n, 1536, generator=fixture)
    controls = torch.softmax(torch.randn(n, 64, generator=fixture), 1)
    indices = torch.arange(n)
    src, dst = torch.tensor([0, 1, 2, 3, 4, 5, 6]), torch.tensor([1, 2, 3, 4, 5, 6, 0])
    edges = frozen.prepare_edges({name: (src, dst, torch.ones(n)) for name in frozen.RELATIONS}, n, "cpu")
    reward = torch.randn(n, hidden, generator=fixture)
    delta = torch.randn(n, 5000, generator=fixture)
    original.context_selector.chunk_size = repaired.context_selector.chunk_size = 3
    original.train(); repaired.train()

    def run(model):
        torch.set_rng_state(original_rng)
        sampler = torch.Generator().manual_seed(992)
        result = model(blocks, masks, edges, text, controls, indices, sparse=True, sampler_generator=sampler)
        sampler_after_forward = sampler.get_state().clone()
        loss = (result["query"] * reward).sum() + .01 * model.project_delta(delta).square().mean()
        loss.backward()
        assert torch.equal(sampler_after_forward, sampler.get_state()), "Backward consumed sampler RNG"
        gradients = {name: None if p.grad is None else p.grad.clone() for name, p in model.named_parameters()}
        return result, gradients, torch.get_rng_state().clone(), sampler.get_state().clone()

    left, lg, lr, ls = run(original)
    right, rg, rr, rs = run(repaired)
    for name in left:
        assert torch.equal(left[name], right[name]), "Noise-on forward mismatch: " + name
    for name in lg:
        assert (lg[name] is None) == (rg[name] is None), "Gradient presence mismatch: " + name
        if lg[name] is not None:
            assert torch.equal(lg[name], rg[name]), "Noise-on backward mismatch: " + name
    assert torch.equal(lr, rr) and torch.equal(ls, rs), "Noise-on RNG consumption changed"

    deterministic = initialize(seed, dimensions, sampler_noise_enabled=False, **architecture)
    deterministic.context_selector.chunk_size = 3
    selector = deterministic.context_selector
    # Hold the encoded graph fixed: graph dropout intentionally remains active
    # in full-model training, so only selection train/eval parity is claimed.
    fixed_node = left["node_embeddings"].detach().clone().requires_grad_()
    sampler = torch.Generator().manual_seed(86)
    sampler_before = sampler.get_state().clone()
    selector.train()
    before = selector(fixed_node, text, indices, sparse=True, sampler_generator=sampler)
    (before[0] * reward).sum().backward()
    selector_gradient = float(selector.score.weight.grad.norm())
    assert selector_gradient > 1e-7, "Noise-off hard selection lost its ST gradient"
    assert torch.equal(sampler_before, sampler.get_state()), "Noise-off selection consumed sampler RNG"
    selector.eval()
    after = selector(fixed_node.detach(), text, indices, sparse=True, sampler_generator=sampler)
    for train_value, eval_value in zip(before, after):
        assert torch.equal(train_value.detach(), eval_value), "Noise-off train/eval selection mismatch"
    assert all(layer.dropout.p == .2 for layer in deterministic.layers)

    frozen_target = initialize(seed, dimensions, sampler_noise_enabled=False,
                               freeze_delta_projection=True, **architecture)
    initial_A = original.delta_projection.weight.detach().clone()
    assert torch.equal(frozen_target.delta_projection.weight, initial_A), "Frozen target is not the original seeded A"
    assert not frozen_target.delta_projection.weight.requires_grad
    optimizer = torch.optim.AdamW(frozen_target.parameters(), lr=.01, weight_decay=.1)
    frozen_target.train()
    before_score = frozen_target.context_selector.score.weight.detach().clone()
    result = frozen_target(blocks, masks, edges, text, controls, indices, sparse=True)
    target = frozen_target.project_delta(delta)
    loss = ((result["context"] - target) ** 2).mean() + (result["query"] * reward).sum()
    loss.backward(); optimizer.step()
    assert frozen_target.delta_projection.weight.grad is None
    assert torch.equal(initial_A, frozen_target.delta_projection.weight), "Optimizer changed frozen seeded A"
    assert not torch.equal(before_score, frozen_target.context_selector.score.weight), "Optimizer did not train the selector"

    raw = initialize(seed, dimensions, sampler_noise_enabled=False, freeze_delta_projection=True, **architecture)
    raw_rng = torch.get_rng_state().clone()
    raw_next = torch.rand(16)
    ag = initialize(seed, dimensions, node_initializer="alphagenome", sampler_noise_enabled=False,
                    freeze_delta_projection=True, **architecture)
    shared_count = _assert_same_state(raw, ag, shared_only=True)
    assert torch.equal(raw_rng, torch.get_rng_state()), "AG construction changed post-reference RNG"
    assert torch.equal(raw_next, torch.rand(16)), "AG changed downstream random draws"
    assert {name: ag.blocks[name][0].in_features for name in ag.modalities} == AG_BLOCK_DIMS
    assert all(ag.blocks[name][0].out_features == 32 for name in ag.modalities)
    assert ag.fusion[0].in_features == raw.fusion[0].in_features == 132
    report = {
        "passed": True, "baseline_state_tensors_identical": parity_state_count,
        "noise_on_forward_backward_exact": True, "noise_on_rng_exact": True,
        "noise_off_fixed_graph_train_eval_exact": True,
        "noise_off_selector_gradient_norm": selector_gradient,
        "noise_off_sampler_rng_unchanged": True,
        "graph_dropout_preserved": .2,
        "frozen_A_matches_original_seed": True, "frozen_A_unchanged_after_AdamW": True,
        "selector_updates_with_frozen_A": True,
        "AG_shared_state_tensors_identical": shared_count,
        "AG_downstream_rng_exact": True, "AG_all_coordinates_retained": dict(AG_BLOCK_DIMS),
    }
    print("CONTEXT_REPAIR_MODEL_SELF_TEST", json.dumps(report, sort_keys=True), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Use --self-test; training belongs to the experiment harness")
    self_test()
