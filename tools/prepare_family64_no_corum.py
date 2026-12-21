"""Refit main Family64 without CORUM; preserve the complete control branch."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rico.domain.mil.serialization import file_sha256, save_tensor_file, tensor_sha256
from rico.identifiers import load_gene_catalog
from rico.priors.gene_annotations import GeneAnnotations
from rico.priors.supervised_family import fit_grouped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    args = p.parse_args()
    tick = time.monotonic()
    root = Path.cwd()
    base = args.baseline
    manifest = json.loads((base / "manifest.json").read_text())
    assert (
        file_sha256(base / "dependency.pt") == manifest["files"]["dependency"]["sha256"]
    )
    state = torch.load(base / "dependency.pt", map_location="cuda", weights_only=True)
    payload = torch.load(
        base / "response_data.pt", map_location="cpu", weights_only=True
    )
    data = payload["data"]
    ep = data["episodes"]
    unified_path = root / "inputs/unified/dependency.pt"
    unified_manifest = json.loads((unified_path.parent / "manifest.json").read_text())
    assert (
        file_sha256(unified_path) == unified_manifest["files"]["dependency"]["sha256"]
    )
    unified = torch.load(unified_path, map_location="cpu", weights_only=True)[
        "unified_inputs"
    ]
    catalog_path = Path("/home/machina/rico/inputs/regenerated/gene_catalog.json")
    catalog = load_gene_catalog(catalog_path)
    annotations = GeneAnnotations.from_unified(catalog, unified)
    n = len(annotations.catalog.genes)
    perts = np.empty(n, object)
    hgnc = np.empty(n, object)
    for split, rows in data["split_rows"].items():
        perts[rows.numpy()] = data["perturbations"][split]
        hgnc[rows.numpy()] = [
            unified["gene_hgnc_ids"][i] for i in ep["roots"][split].tolist()
        ]
    membership_matrix = annotations.rows_for(list(hgnc))
    rows = data["split_rows"]["fit"].cuda()
    family, parts, main_receipt = fit_grouped(
        dict(modern_annotations=membership_matrix),
        rows,
        state["family_target"],
        dict(modern_annotations=1.0),
    )
    state["family"] = family
    state["student_family"] = family.clone()
    state["proxy_family"] = family.clone()
    receipt = dict(
        schema_version=1,
        features=6757,
        groups=676,
        go_terms=5628,
        keywords=453,
        hash_features=False,
        superclass_flags=False,
        per_gene_truncation=False,
        canonical_identity_class="rico.identifiers.GeneCatalog / GeneIdentity",
        catalog_sha256=file_sha256(catalog_path),
        annotation_source_hashes=annotations.source_hashes,
        baseline_dependency_sha256=manifest["files"]["dependency"]["sha256"],
        main=main_receipt,
        control_branch="unchanged from baseline",
        consumers_rebuilt=["teacher Family64", "student Family64", "proxy Family64"],
        corum_in_main_design=False,
        control_branch_unchanged=True,
        HOLD_targets_read=False,
    )
    state["modern_family_receipt"] = receipt
    state["student_family_intervention"] = dict(
        source_removed="corum",
        removal_scope="main_family64_design",
        projection_refitted=True,
        output_scaling_refitted=True,
        modern_annotations=True,
        source_hashes=receipt["annotation_source_hashes"],
    )
    out = root / "inputs/family64_no_corum_all"
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "manifest.json").exists(), "Prepared ablation already exists"
    state["proxy_family_intervention"] = dict(
        source_removed="corum",
        removal_scope="main_family64_design",
        descriptor_sha256=tensor_sha256(family),
        modern_annotations=True,
    )
    assert main_receipt["widths"] == dict(modern_annotations=6757)
    assert torch.equal(state["family"], state["student_family"]) and torch.equal(
        state["family"], state["proxy_family"]
    )
    assert all(
        torch.isfinite(state[k]).all()
        for k in ("family", "student_family", "proxy_family", "control_family")
    )
    save_tensor_file(out / "dependency.pt", state)
    for name in (
        "response_data.pt",
        "cell_pool.pt",
        "tune_truth.npz",
        "hold_truth.npz",
    ):
        os.link(base / name, out / name)
    m = copy.deepcopy(manifest)
    m["files"]["dependency"].update(
        sha256=file_sha256(out / "dependency.pt"),
        bytes=(out / "dependency.pt").stat().st_size,
    )
    m["student_family_intervention"] = state["student_family_intervention"]
    m["proxy_family_intervention"] = state["proxy_family_intervention"]
    m.update(
        modern_family=receipt,
        scope="CORUM absent from main Family64 regression; teacher/student/proxy refitted. Complete control branch and graph/process evidence preserved.",
    )
    (out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    (out / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "NO_CORUM_FAMILY_READY",
        json.dumps(
            dict(
                seconds=time.monotonic() - tick,
                main_width=6757,
                control_branch_unchanged=True,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
