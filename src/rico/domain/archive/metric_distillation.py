"""Distill frozen teacher keys in the exact shared retrieval embedding.

The teacher response is detached; the one live W and H are used on both sides.
Set detach_metric to route this loss only into the student/graph while W/H
continue learning from retrieval. Forward values are identical in both modes.
Their existing anchors constrain geometry changes. At W=I, with the same
nonzero biological identity on both sides, this is half the raw cosine loss.
Weight2 therefore matches the original response gradient at initialization.
"""
from __future__ import annotations

import torch.nn.functional as F


def metric_alignment(model, query, teacher_key, identity, *, detach_metric=False):
    student = model.embed(query, identity, detach_metric=detach_metric)
    teacher = model.embed(teacher_key.detach(), identity, detach_metric=detach_metric)
    return 1 - F.cosine_similarity(student, teacher, dim=1).mean()
