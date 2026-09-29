"""Distill frozen teacher keys in the exact shared retrieval embedding.

The teacher response is detached; the one live W and H are used on both sides.
Their existing anchors constrain geometry changes. At W=I, with the same
nonzero biological identity on both sides, this is half the raw cosine loss.
Weight2 therefore matches the original response gradient at initialization.
"""
from __future__ import annotations

import torch.nn.functional as F


def metric_alignment(model, query, teacher_key, identity):
    student = model.embed(query, identity)
    teacher = model.embed(teacher_key.detach(), identity)
    return 1 - F.cosine_similarity(student, teacher, dim=1).mean()
