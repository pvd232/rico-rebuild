"""One-factor annotation controls with fixed teacher, control and proxy state."""

import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from rico.domain.shared_program.serialization import file_sha256, save_tensor_file
from rico.identifiers import GeneCatalog, load_gene_catalog
from rico.priors.family64 import GeneFamilyConfig, build_gene_family
from rico.priors.modern_annotations import ModernGeneAnnotations
from rico.priors.supervised_family import fit_grouped
from rico.priors.uniprot import read_uniprot_feature_rows

ROOT = Path("/home/machina/rico-corum-isolation")
RAW = Path(
    "/home/machina/rico-controlstate-stopping-experiment/direct_mil_gap/modern_descriptor_sources/modern_raw"
)


def source_blocks(root):
    base = ROOT / "inputs/corum_student_removed"
    m = json.loads((base / "manifest.json").read_text())
    assert file_sha256(base / "dependency.pt") == m["files"]["dependency"]["sha256"]
    state = torch.load(base / "dependency.pt", map_location="cpu", weights_only=True)
    data = torch.load(base / "response_data.pt", map_location="cpu", weights_only=True)[
        "data"
    ]
    unified_path = root / "inputs/unified/dependency.pt"
    unified_manifest = json.loads((unified_path.parent / "manifest.json").read_text())
    assert (
        file_sha256(unified_path) == unified_manifest["files"]["dependency"]["sha256"]
    )
    unified = torch.load(unified_path, map_location="cpu", weights_only=True)[
        "unified_inputs"
    ]
    catalog = load_gene_catalog(
        Path("/home/machina/rico/inputs/regenerated/gene_catalog.json")
    )
    ids = np.empty(len(catalog.genes), object)
    perts = np.empty(len(ids), object)
    for s, rows in data["split_rows"].items():
        ids[rows] = [unified["gene_hgnc_ids"][i] for i in data["episodes"]["roots"][s]]
        perts[rows] = data["perturbations"][s]
    byid = {g.hgnc_id: g for g in catalog.genes}
    catalog = GeneCatalog(genes=tuple(byid[h] for h in ids))
    source_files = sorted(RAW.rglob("chunk_*.tsv")) + [
        next(RAW.rglob("hgnc_complete_set.json")),
        next(RAW.rglob("uniprot_feature_requests.json")),
    ]
    hashes = {str(p): file_sha256(p) for p in source_files}
    assert all(hashes[str(p)] == p.parent.name for p in source_files)
    request = json.loads(next(RAW.rglob("uniprot_feature_requests.json")).read_text())
    requests = NS(
        gene_accessions=tuple(
            NS(hgnc_id=r["hgnc_id"], accessions=r["accessions"])
            for r in request["gene_accessions"]
        )
    )
    records = tuple(
        r
        for p in sorted(RAW.rglob("chunk_*.tsv"))
        for r in read_uniprot_feature_rows(p)
    )
    hgnc = next(RAW.rglob("hgnc_complete_set.json")).read_bytes()
    legacy = build_gene_family(catalog, hgnc, requests, records, GeneFamilyConfig())
    uncapped = build_gene_family(
        catalog,
        hgnc,
        requests,
        records,
        GeneFamilyConfig(maximum_active_per_gene=100000),
    )
    assert legacy.metadata.columns == uncapped.metadata.columns
    columns = legacy.metadata.columns
    hash_cols = np.array(["DISAMBIG:" in c for c in columns])
    flag_cols = np.array([c.startswith("superclass:") for c in columns])
    f = ROOT / "inputs/corum_raw_sources/parent/fixed/family.npz"
    hashes[str(f)] = file_sha256(f)
    assert (
        hashes[str(f)] in state["student_family_intervention"]["source_hashes"].values()
    )
    with np.load(f, allow_pickle=False) as z:
        names = np.concatenate(
            [z["perts_" + s].astype(str) for s in ("fit", "tune", "hold")]
        )
        ix = {n: i for i, n in enumerate(names)}
        old = z["source_selected_raw"][[ix[str(n)] for n in perts]].copy()
    np.testing.assert_array_equal(legacy.matrix, old[:, :8810])
    f = ROOT / "inputs/corum_raw_sources/external_sequence/primitive_features.npz"
    hashes[str(f)] = file_sha256(f)
    assert (
        hashes[str(f)] in state["student_family_intervention"]["source_hashes"].values()
    )
    with np.load(f, allow_pickle=False) as z:
        ix = {str(n): i for i, n in enumerate(z["names"])}
        ix = [ix[str(n)] for n in perts]
        go = z["go"][ix].astype(np.float32)
        go /= np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-8)
        go = np.concatenate((go, z["go_mask"][ix, None].astype(np.float32)), 1)
    modern = ModernGeneAnnotations.from_unified(catalog, unified).rows_for(list(ids))
    variants = dict(
        legacy=legacy.matrix,
        no_hash=legacy.matrix[:, ~hash_cols],
        no_flags=legacy.matrix[:, ~flag_cols],
        uncapped=uncapped.matrix,
        modern=modern,
        modern_no_go=modern,
    )
    report = dict(
        source_hashes=hashes,
        legacy_raw_exact_replay=True,
        legacy_width=legacy.matrix.shape[1],
        hash_columns=int(hash_cols.sum()),
        flag_columns=int(flag_cols.sum()),
        cap_affected_genes=int(np.any(legacy.matrix != uncapped.matrix, axis=1).sum()),
        cap_removed_memberships=int((uncapped.matrix - legacy.matrix).sum()),
        fit_cap_affected_genes=int(
            np.any(legacy.matrix != uncapped.matrix, axis=1)[
                data["split_rows"]["fit"]
            ].sum()
        ),
        modern_width=modern.shape[1],
        HOLD_outcomes_read=False,
        scope="Only student_family changes; teacher, control, proxy descriptors, Interaction112 and noise scale remain exact baseline.",
        one_factor_arms=[
            "no_hash: delete hash columns, keep capped memberships",
            "no_flags: delete superclass columns",
            "uncapped: restore memberships, keep same feature vocabulary and hashes/flags",
            "modern: complete canonical annotations, keep GO257",
            "modern_no_go: modern annotations and remove GO257",
        ],
    )
    return base, m, state, data, variants, old[:, -128:], go, report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    root = Path.cwd()
    base, manifest, state, data, variants, corum, go, report = source_blocks(root)
    out = root / "archive/reports/annotation_covariates"
    out.mkdir(parents=True, exist_ok=True)
    print("ANNOTATION_COVARIATES", json.dumps(report), flush=True)
    if a.audit_only:
        (out / "source_audit.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    rows = data["split_rows"]["fit"].cuda()
    target = state["family_target"].cuda()
    reference = None
    for name, features in variants.items():
        blocks = dict(gene_family=features, corum=corum)
        if name != "modern_no_go":
            blocks["go257"] = go
        full, parts, receipt = fit_grouped(
            blocks, rows, target, {n: 1.0 for n in blocks}
        )
        direct = full - parts["corum"]
        if name == "legacy":
            error = float((direct.cpu() - state["student_family"]).abs().max())
            assert error < 0.001, error
            reference = direct
            report["baseline_replay_max_abs"] = error
        receipt.update(
            variant=name,
            student_change_rms=float((direct - reference).square().mean().sqrt()),
            fit_target_mse=float((full[rows] - target).square().mean()),
            full_family_rebuilt_for_decomposition_only=True,
            preserved=[
                "teacher",
                "control",
                "canonical proxies",
                "student noise",
                "Interaction112",
            ],
            source_hashes=report["source_hashes"],
        )
        current = dict(state)
        current["student_family"] = direct.cpu()
        current["annotation_covariate"] = receipt
        current["student_family_intervention"] = dict(
            source_removed="corum",
            annotation_covariate=name,
            projection_refitted=True,
            output_scaling_refitted=True,
        )
        folder = root / "inputs" / ("annotation_covariate_" + name)
        folder.mkdir(parents=True, exist_ok=True)
        save_tensor_file(folder / "dependency.pt", current)
        for f in (
            "response_data.pt",
            "cell_pool.pt",
            "tune_truth.npz",
            "hold_truth.npz",
        ):
            if not (folder / f).exists():
                os.link(base / f, folder / f)
        m = copy.deepcopy(manifest)
        m["files"]["dependency"].update(
            sha256=file_sha256(folder / "dependency.pt"),
            bytes=(folder / "dependency.pt").stat().st_size,
        )
        m["annotation_covariate"] = receipt
        m["student_family_intervention"] = current["student_family_intervention"]
        (folder / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        print("PREPARED", name, json.dumps(receipt), flush=True)
    (out / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
