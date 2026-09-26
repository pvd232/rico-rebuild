"""Compare released membership, native cell counts and the canonical RICO split.

All response-strength summaries are descriptive, never a selection rule.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import torch

from rico.research.architecture_sweep.io import read, sha, write

from .paper_split_inputs import (
    MANIFEST,
    MANIFEST_SHA,
    PARENT,
    released_partition,
    scoring_union,
)

NATIVE = Path(
    "/home/machina/paper-reproductions-20260926/TxPert/cache/K562_single_cell_line"
)


def audit(out: Path) -> dict[str, Any]:
    """Record exact intersections and paper-versus-release differences without fitting."""
    if sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Pinned manifest changed")
    pickle_path = NATIVE / "splits/train_test_split.pkl"
    if (
        sha(pickle_path)
        != "d05a0fe13bf24a4892a54ed8840d67c0a8322456e8a7ba50625b3ab0dd6f464c"
    ):
        raise ValueError("Released original manifest bytes changed")
    raw_manifest = read(MANIFEST)
    part = released_partition(raw_manifest)
    old = torch.load(PARENT / "data.pt", map_location="cpu", weights_only=True)
    old_ids = {s: old["ids_" + s] for s in ("fit", "tune", "hold")}
    new_ids = {s: list(getattr(part, s)) for s in old_ids}
    truth = scoring_union()
    lookup = {name: i for i, name in enumerate(truth["ids"])}
    strengths = np.linalg.norm(truth["truth"].astype(np.float64), axis=1)
    cuts = np.quantile(
        strengths[[lookup[x] for x in old_ids["fit"]]], [0.25, 0.5, 0.75]
    )
    memberships = {"original": old_ids, "released": new_ids}
    result: dict[str, Any] = {
        "manifest_json_sha256": MANIFEST_SHA,
        "original_pickle_sha256": sha(pickle_path),
        "source": "TxPert Zenodo 15420279 K562 release",
        "native_h5ad_sha256": sha(NATIVE / "de_adata_test.h5ad"),
        "old_to_new_intersections": {},
        "descriptive_split_statistics": {},
        "original_FIT_norm_thresholds": cuts.tolist(),
        "split_memberships": memberships,
        "adapert_status": "Native counts and control arithmetic match Table 4/5, not author-ID proof",
        "txpert_paper_target_ratios": [0.5625, 0.1875, 0.25],
        "onboarding_function_default_ratios_not_released_manifest": [0.65, 0.10, 0.25],
    }
    for old_split, ids in old_ids.items():
        result["old_to_new_intersections"][old_split] = {
            new_split: sorted(set(ids) & set(other))
            for new_split, other in new_ids.items()
        }
    for name, groups in memberships.items():
        result["descriptive_split_statistics"][name] = {}
        for split, ids in groups.items():
            rows = np.asarray([lookup[x] for x in ids])
            norm, count = strengths[rows], truth["counts"][rows]
            result["descriptive_split_statistics"][name][split] = {
                "perturbations": len(ids),
                "canonical_cells": int(count.sum()),
                "cell_count_quantiles": np.quantile(
                    count, [0, 0.25, 0.5, 0.75, 1]
                ).tolist(),
                "response_norm_quantiles": np.quantile(
                    norm, [0, 0.25, 0.5, 0.75, 1]
                ).tolist(),
                "strength_quartile_counts": np.bincount(
                    np.digitize(norm, cuts), minlength=4
                ).tolist(),
            }
    used = set(sum(list(raw_manifest.values()), []))
    native = ad.read_h5ad(NATIVE / "de_adata_test.h5ad", backed="r")
    obs = native.obs
    if not isinstance(obs, pd.DataFrame):
        raise TypeError("Native observation metadata must be an in-memory DataFrame")
    counts = {s: int(obs["condition"].isin(v).sum()) for s, v in raw_manifest.items()}
    result["native"] = {
        "shape": list(native.shape),
        "cells_by_manifest_split": counts,
        "control_cells": int((obs["condition"] == "ctrl").sum()),
        "manifest_entries": {s: len(v) for s, v in raw_manifest.items()},
        "treated_perturbations": {s: len(v) for s, v in new_ids.items()},
        "unassigned_conditions": {
            str(k): int(v)
            for k, v in obs.loc[~obs["condition"].isin(sorted(used)), "condition"]
            .value_counts()
            .items()
            if v
        },
        "batches": int(obs["batch"].nunique()),
        "genes": native.var_names.tolist(),
    }
    if counts != {"train": 111770, "val": 10918, "test": 38475}:
        raise ValueError("Native fingerprint differs from source paper table")
    native.file.close()
    published = set(sum(list(new_ids.values()), []))
    result["original_perturbations_excluded_by_release"] = sorted(
        set(lookup) - published
    )
    result["missing_from_original_universe"] = sorted(published - lookup.keys())
    result["intersection_counts"] = {
        s: {t: len(v) for t, v in row.items()}
        for s, row in result["old_to_new_intersections"].items()
    }
    write(out / "split_audit.json", result)
    print(
        "PAPER_SPLIT_AUDIT",
        json.dumps(
            {
                k: result[k]
                for k in ("intersection_counts", "descriptive_split_statistics")
            }
        ),
        flush=True,
    )
    return result
