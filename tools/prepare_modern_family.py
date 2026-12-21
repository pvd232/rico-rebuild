"""Fit Family64 from the archived gene annotations and protein complexes."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rico.domain.ctrl19_holdout import Ctrl19HoldoutConfig, _fit_distribution_mlp
from rico.domain.mil.serialization import file_sha256, save_tensor_file, tensor_sha256
from rico.identifiers import load_gene_catalog
from rico.priors.family64 import load_prior_build
from rico.priors.gene_annotations import GeneAnnotations
from rico.priors.supervised_family import fit_grouped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--raw-family", type=Path, required=True)
    p.add_argument("--biological", type=Path, required=True)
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
    oldhash = file_sha256(args.raw_family)
    known = state["student_family_intervention"]["source_hashes"]
    assert oldhash in known.values(), "Raw CORUM source hash differs"
    with np.load(args.raw_family, allow_pickle=False) as z:
        oldperts = np.concatenate(
            [z["perts_" + s].astype(str) for s in ("fit", "tune", "hold")]
        )
        lookup = {p: i for i, p in enumerate(oldperts)}
        corum = z["source_selected_raw"][
            [lookup[str(p)] for p in perts], 8810 + 128 + 256 :
        ].copy()
    assert corum.shape == (n, 128)
    family, parts, main_receipt = fit_grouped(
        dict(modern_annotations=membership_matrix, corum=corum),
        rows,
        state["family_target"],
        dict(modern_annotations=1.0, corum=1.0),
    )
    direct = family - parts["corum"]
    state["family"] = family
    state["student_family"] = direct
    # Keep the control branch's PPI, GRN and CORUM evidence; replace only gene-family source content.
    prod = Path("/home/machina/rico")
    legacy = Path("/home/machina/rico-controlstate-stopping-experiment")
    paths = dict(
        ppi_spectral=legacy / "direct_mil_1500_clean_recovery/sources/ppi_spectral.npz",
        grn_ppr_src=legacy
        / "grn_recovery_comparison/36109862564/features/ppi_joung_src.npz",
        corum=prod / "inputs/regenerated/priors/corum.npz",
    )
    cindex = {g.hgnc_id: i for i, g in enumerate(catalog.genes)}
    ix = [cindex[h] for h in hgnc]
    blocks = dict(modern_annotations=membership_matrix)
    for name, path in paths.items():
        blocks[name] = np.asarray(
            load_prior_build(path, catalog=catalog).matrix, np.float32
        )[ix]
    control_family, _, control_receipt = fit_grouped(
        blocks,
        rows,
        state["family_target"],
        {n: 0.125 if n == "ppi_spectral" else 1.0 for n in blocks},
    )
    control_family *= 1.4
    state["control_family"] = control_family
    bio = torch.load(args.biological, map_location="cpu", weights_only=True)
    assert bio["gene_hgnc_ids"] == unified["gene_hgnc_ids"]
    for split, idx in data["split_rows"].items():
        torch.testing.assert_close(
            bio["catalog_to_gene"][idx], ep["roots"][split], rtol=0, atol=0
        )
    features = {
        s: control_family[idx.cuda()].cpu().numpy()
        for s, idx in data["split_rows"].items()
    }
    with torch.random.fork_rng(devices=[0]):
        prob, weights, epoch, loss = _fit_distribution_mlp(
            features,
            bio["control_targets"]["fit"].numpy(),
            bio["control_targets"]["tune"].numpy(),
            Ctrl19HoldoutConfig(device="cuda", refit_scope="fit_only"),
        )
    observed = bio["observed_control_fit"].cuda().double()
    design = torch.cat(
        (observed, torch.ones(len(observed), 1, device="cuda", dtype=torch.float64)), 1
    )
    penalty = torch.eye(design.shape[1], device="cuda", dtype=torch.float64) * 100
    penalty[-1, -1] = 0
    target = (data["fit_truth"] - data["response_deltas"]).cuda().double()
    beta = torch.linalg.solve(design.T @ design + penalty, design.T @ target)
    mu = prob["fit"].mean(0)
    sd = np.maximum(prob["fit"].std(0), 1e-6)
    state["control"] = {}
    state["shift"] = {}
    for split, value in prob.items():
        v = torch.as_tensor(value, device="cuda")
        ctrl = (v @ bio["cluster_decoder"].cuda().float()).double()
        state["shift"][split] = (
            torch.cat(
                (ctrl, torch.ones(len(ctrl), 1, device="cuda", dtype=torch.float64)), 1
            )
            @ beta
        ).float()
        state["control"][split] = torch.as_tensor((value - mu) / sd, device="cuda")
    state.update(
        control_model=weights, control_selected_epoch=epoch, control_tune_KL=loss
    )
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
        raw_corum_sha256=oldhash,
        control_source_hashes={n: file_sha256(v) for n, v in paths.items()},
        biological_targets_sha256=file_sha256(args.biological),
        main=main_receipt,
        control=control_receipt,
        control_selected_epoch=epoch,
        control_tune_KL=loss,
        consumers_rebuilt=[
            "teacher Family64",
            "direct student Family64 minus CORUM",
            "proxy Family64",
            "control Family64 and predictor and shift",
        ],
        HOLD_targets_read=False,
    )
    state["modern_family_receipt"] = receipt
    state["student_family_intervention"] = dict(
        source_removed="corum",
        projection_refitted=True,
        output_scaling_refitted=True,
        modern_annotations=True,
        source_hashes=receipt["annotation_source_hashes"],
    )
    schema = root / "inputs/modern_annotation_sources"
    schema.mkdir(parents=True, exist_ok=True)
    (schema / "gene_catalog.json").write_text(
        annotations.catalog.model_dump_json(indent=2) + "\n"
    )
    np.savez_compressed(
        schema / "memberships.npz",
        hgnc_ids=np.array([g.hgnc_id for g in annotations.catalog.genes]),
        columns=np.array(annotations.columns),
        matrix=annotations.matrix.astype(np.uint8),
    )
    (schema / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for mode in ("retained", "removed"):
        out = root / "inputs" / ("modern_family_proxy_" + mode)
        out.mkdir(parents=True, exist_ok=True)
        current = dict(state)
        if mode == "removed":
            current["proxy_family"] = direct.clone()
            current["proxy_family_intervention"] = dict(
                source_removed="corum",
                descriptor_sha256=tensor_sha256(direct),
                modern_annotations=True,
            )
        else:
            current.pop("proxy_family", None)
            current.pop("proxy_family_intervention", None)
        save_tensor_file(out / "dependency.pt", current)
        for name in (
            "response_data.pt",
            "cell_pool.pt",
            "tune_truth.npz",
            "hold_truth.npz",
        ):
            if not (out / name).exists():
                os.link(base / name, out / name)
        m = copy.deepcopy(manifest)
        m["files"]["dependency"].update(
            sha256=file_sha256(out / "dependency.pt"),
            bytes=(out / "dependency.pt").stat().st_size,
        )
        m["student_family_intervention"] = current["student_family_intervention"]
        if "proxy_family_intervention" in current:
            m["proxy_family_intervention"] = current["proxy_family_intervention"]
        m.update(
            modern_family=receipt,
            scope="Modern canonical HGNC/GO/keyword memberships, no hashes or superclass flags; fresh FIT Family64 and control dependencies; CORUM removed from student, "
            + mode
            + " in proxy descriptors.",
        )
        (out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(
        "MODERN_FAMILY_READY",
        json.dumps(
            dict(
                seconds=time.monotonic() - tick, control_TUNE_KL=loss, main=main_receipt
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
