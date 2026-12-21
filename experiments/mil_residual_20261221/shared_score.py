"""Verify saved predictions and compare two post-selection process corrections.

Run in the scoring workspace as arm.shared_score with the generated arm and
per-configuration library first on PYTHONPATH. Only this machine sees HOLD.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

from rico.domain.mil import inference

from . import raw_score, shared, step_layers
from .score_joint import pearson
from .trial.off_basis import recover
from .weights import adjust

if TYPE_CHECKING:
    from rico.domain.mil.graph_neighborhoods import RegulatoryNeighborhoods
    from rico.domain.mil.inputs import ResponseEnvironment
    from rico.domain.mil.tensors import GraphPack

    from .raw_fit import AnnotationModel

original = raw_score.score_model


def score(
    model: AnnotationModel,
    env: ResponseEnvironment,
    arm: str,
    seed: int,
    targets: dict[str, Any],
    scores: dict[str, Any],
    direct: Tensor,
    record: dict[str, Any],
) -> None:
    """Score unchanged MIL first. At fixed support, test true and permuted priors."""
    original(model, env, arm, seed, targets, scores, direct, record)
    ep = env.episodes
    assert not hasattr(model, "aux_process") and not hasattr(
        model.core, "step_similarity"
    )
    os.environ["MIL_PRIORS"] = "raw/work/priors.npz"
    p, order = shared.snapshot()
    p = p.to(ep.values.device)
    ids = torch.cat([ep.roots[k] for k in ("fit", "tune", "hold")])
    assert len(ids.unique()) == len(p)
    cosine = p.new_zeros(ep.gene_count, 1703).index_copy_(0, ids, p @ p[:1703].T)
    ordered = ep.similarity.topk(17, dim=1)
    reweight = step_layers.reweight
    for split, (rows, target) in targets.items():
        for label, prior in (
            ("zero", None),
            ("true", cosine),
            ("shuffle", cosine[:, order.to(p.device)]),
        ):
            changes = []
            parts = []

            def rerank(
                episode: RegulatoryNeighborhoods,
                pack: GraphPack,
                roots: Tensor,
                hidden: Tensor | None,
                logits: Tensor,
                indices: Tensor,
            ) -> GraphPack:
                # Candidate IDs are fixed before process knowledge reaches the logits.
                assert hidden is None
                torch.ops.aten._assert_async.msg(
                    (indices == ordered.indices).all(), "Donor order changed"
                )
                if prior is not None:
                    logits = logits + 0.18 * prior.gather(1, indices)
                result = reweight(episode, pack, roots, hidden, logits, indices)
                changes.append((result["seed"] - pack["seed"]).abs().amax())
                return result

            def capture(pred: Tensor, weights: Tensor, bank: Tensor) -> Tensor:
                parts.append(
                    recover(pred, adjust(weights, direct, "reliability"), bank)
                )
                return recover(pred, weights, bank)

            with (
                patch.object(model.core, "step_similarity", ep.similarity, create=True),
                patch.object(step_layers, "reweight", rerank),
                patch.object(inference, "recover", capture),
            ):
                inference.predict_split(
                    model, env, split, torch.as_tensor(rows, device="cuda")
                )
            effect = float(torch.stack(changes).max())
            record[f"{split}_{label}_max_change"] = effect
            measured = pearson(torch.cat(parts).cpu().numpy(), target)
            if prior is None:
                assert effect < 1e-5
                np.testing.assert_allclose(
                    measured, scores[split][f"{arm}_{seed}"], rtol=1e-5, atol=1e-6
                )
            else:
                assert effect > 1e-5
            scores[split][f"{label}_{seed}"] = measured


if __name__ == "__main__":
    arm = sys.argv[1]
    assert arm in shared.ARMS
    with patch.object(raw_score, "score_model", score):
        raw_score.replay(arm)
