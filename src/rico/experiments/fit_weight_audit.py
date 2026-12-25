"""Inspect existing full-FIT reliability weights beside frozen outer-FIT diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from viper.artifacts import artifact_reference
from viper.cloud import PublicationTarget
from viper.references import GitFileRef
from viper.storage import ArtifactStore, load_storage_settings, workflow

from rico.plans.model_inputs import read_references

RESPONSE_SHA = "98183eb810769c3db433ce7ec647b76b3e211ee14c8462c35c7b462bad6d4e96"
DEPENDENCY_SHA = "8b3c6ad5518d937a3a0789a092bb82a3392921eb9beb3747edae147da5d423fa"


def compare(
    x: np.ndarray, mask: np.ndarray, cols: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Compare original full-bank weights descriptively, not fold-refit weights."""
    groups = (np.ones(len(x), bool), mask, ~mask)
    stats = [
        (
            int(m.sum()),
            float(x[m].mean()),
            np.quantile(x[m], [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
        )
        for m in groups[1:]
    ]
    corrs = {}
    for name in ("half_all", "half_20", "half_40", "half_80", "pearson"):
        col = cols[name]
        corrs[name] = [
            float(
                spearmanr(x[m & np.isfinite(col)], col[m & np.isfinite(col)]).statistic
            )
            for m in groups
        ]
    return dict(strata=stats, rho_all_pub_extra=corrs)


def audit(root: Path, output: Path) -> None:
    """Access only verified bank identities, mapping small vectors on the CPU."""
    import torch

    settings = load_storage_settings(root)
    target = PublicationTarget(
        repository=settings.repository,
        destination=dict(owner="pvd232", workspace="rico_rebuild"),
    )
    store = ArtifactStore(root, targets=(target,), allow_foreign_local=False)
    p = read_references(
        root
        / "experiments/p7_process_ablation/evidence/learned_g_grouped/selected.json"
    )["response_data"]
    d = read_references(
        root
        / "experiments/model_mil_source_rebuild/runs/canonical/01MACZBK01G64ZC0NK4RFPHM3T/model_inputs.json"
    )["dependency"]
    for ptr in (p, d):
        if isinstance(ptr.run.stored_at, GitFileRef) or not store.discover_snapshot(
            ptr.run.stored_at.snapshot
        ):
            raise ValueError("Original native bank inventory unavailable")
    with workflow(root, targets=(target,)):
        ref = artifact_reference(p.run, p.artifact, root=root)
        dep_ref = artifact_reference(d.run, d.artifact, root=root)
        if ref.sha256 != RESPONSE_SHA or dep_ref.sha256 != DEPENDENCY_SHA:
            raise ValueError("Approved original bank identities differ")
        data = torch.load(
            store.resolve(ref), map_location="cpu", weights_only=True, mmap=True
        )["data"]
        state = torch.load(
            store.resolve(dep_ref), map_location="cpu", weights_only=True, mmap=True
        )
        names = data["perturbations"]["fit"]
        published = set(
            json.loads((root / "configs/inputs/txpert_partition.json").read_text())[
                "fit"
            ]
        )
        mask = np.asarray([name in published for name in names])
        if len(names) != 1703 or int(mask.sum()) != 733:
            raise ValueError("Original FIT membership differs")
        raw = (
            root
            / "experiments/graph_diagnostics/prospective/fit_strata_diagnostic.json"
        ).read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231"
        ):
            raise ValueError("Frozen diagnostic report differs")
        report = json.loads(raw)
        lookup = {name: i for i, name in enumerate(report["perturbations"])}
        order = [lookup[name] for name in names]
        cols = {
            key: np.asarray([np.nan if v is None else v for v in values])[order]
            for key, values in report["per_query"].items()
        }
        result = {
            key: compare(value.numpy(), mask, cols)
            for key, value in (
                ("batch_raw", state["reliability_raw"]),
                ("batch_normalized", state["reliability"]),
                ("residual", state["off_basis"]["reliability"]),
            )
        }
        result["source"] = dict(
            response=p.model_dump(mode="json"),
            dependency=d.model_dump(mode="json"),
            sha=ref.sha256,
            dependency_sha=dep_ref.sha256,
            bytes=ref.bytes,
            scope="Original full 1703 FIT bank; not fold-specific refit weights; descriptive comparison",
        )
    output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    audit(Path.cwd(), parser.parse_args().report)
