"""Decompose frozen main Family64 and remove CORUM only from student identity.

Offline preparation reads existing FIT targets and authenticated prior sources.
It does not fit a new projection, inspect HOLD outcomes, or alter graph/control
or teacher inputs. The original full-source output scale is retained.
"""

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from rico.domain.shared_program.serialization import file_sha256, save_tensor_file
from rico.experiments.archive import direct_mil_external_splits as x


def restore_sources(root):
    from viper.cloud import ViperCloud
    from viper.references import GcsStageResultSnapshotRef, ResolvedFileRef

    receipts = root / "archive/reports/direct_mil_gap/intact_interactions/36387342869-1"
    dest = root / "inputs/corum_raw_sources"
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for name in (
        "cloud_results.ref.json",
        "source_receipts.json",
        "root_source_receipts.json",
        "sequence_source_receipts.json",
    ):
        (dest / name).write_bytes((receipts / name).read_bytes())
        doc = json.loads((dest / name).read_text())
        entries = doc if isinstance(doc, list) else doc.get("files", [])
        if isinstance(entries, list):
            records.extend(entries)
    for relative in (
        "parent/fixed/family.npz",
        "shared_identity.npz",
        "external_sequence/primitive_features.npz",
    ):
        matches = [
            r
            for r in records
            if any(
                str(r.get(k, "")).endswith(relative)
                for k in ("path", "file", "relative_path")
            )
        ]
        usable = [r for r in matches if "snapshot" in r and "viper_path" in r]
        if usable:
            r = usable[0]
            snapshot = GcsStageResultSnapshotRef(**r["snapshot"])
            cloud = ViperCloud.for_snapshot(root, snapshot)
            ref = ResolvedFileRef(
                sha256=r["sha256"],
                bytes=r["bytes"],
                stored_at=cloud.file_ref(snapshot, r["viper_path"]),
            )
        else:
            meta = json.loads((receipts / "cloud_results.ref.json").read_text())
            snapshot = GcsStageResultSnapshotRef(**meta["snapshot"])
            cloud = ViperCloud.for_snapshot(root, snapshot)
            found = [
                f for f in cloud.list_files(snapshot) if f.path.endswith("/" + relative)
            ]
            if len(found) != 1:
                raise ValueError(("Ambiguous source", relative, matches))
            f = found[0]
            ref = ResolvedFileRef(
                sha256=f.sha256,
                bytes=f.bytes,
                stored_at=cloud.file_ref(snapshot, f.path),
            )
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            cloud.fetch_to_path(ref, target)
        if file_sha256(target) != ref.sha256:
            raise ValueError("Restored source hash differs: " + relative)
        print("RESTORED_AUTHENTICATED", relative, ref.sha256, flush=True)
    x.PRIOR = dest


def decompose(raw, fit_rows, widths, targets, standardize):
    rest = np.setdiff1d(np.arange(len(raw)), fit_rows)
    a, b = standardize(raw[fit_rows], raw[rest], widths)
    allx = np.empty((len(raw), a.shape[1] - 1), np.float32)
    allx[fit_rows], allx[rest] = a[:, :-1], b[:, :-1]
    tx = torch.as_tensor(allx, device=targets.device)
    rows = torch.as_tensor(fit_rows, device=targets.device)
    mu = tx[rows].mean(0)
    centered = tx[rows] - mu
    kernel = (centered / 100000.0) @ centered.T
    kernel = (kernel + kernel.T) * 0.5
    kernel.diagonal().add_(1.0)
    chol = torch.linalg.cholesky(kernel)
    cross = ((tx - mu) / 100000.0) @ centered.T
    h = torch.cholesky_solve(cross.T, chol).T
    tm = targets.mean(0, keepdim=True)
    pred = h @ (targets - tm) + tm
    pm = pred[rows].mean(0)
    sd = pred[rows].std(0, unbiased=False).clamp_min(1e-6)
    full = (pred - pm) / sd
    # Evaluate the equivalent primal coefficients in float64 to avoid
    # cancellation from separate large cross-kernel solves. Keep the same
    # original Cholesky factor, target frame, centering and output scale.
    alpha = torch.cholesky_solve((targets - tm).double(), chol.double())
    contributions = {}
    at = 0
    for name, width in widths.items():
        block = slice(at, at + width)
        at += width
        beta = (centered[:, block].double().T @ alpha) / 100000.0
        part = (tx[:, block] - mu[block]).double() @ beta
        contributions[name] = ((part - part[rows].mean(0)) / sd.double()).float()
    return full, contributions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    source = a.root / "inputs/shared_program_external"
    out = a.root / "inputs/corum_student_removed"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text())
    for key in ("dependency", "response_data"):
        assert file_sha256(source / (key + ".pt")) == manifest["files"][key]["sha256"]
    state = torch.load(source / "dependency.pt", map_location="cuda", weights_only=True)
    data = torch.load(
        source / "response_data.pt", map_location="cpu", weights_only=True
    )["data"]
    restore_sources(a.root)
    refs = {}
    family = x.c.load(x.source_file("parent/fixed/family.npz", refs))
    shared = x.c.load(x.source_file("shared_identity.npz", refs))
    primitive = x.c.load(
        x.source_file("external_sequence/primitive_features.npz", refs)
    )
    catalog = np.concatenate([shared["perts_" + s] for s in x.SPLITS])
    for split in x.SPLITS:
        np.testing.assert_array_equal(
            catalog[data["split_rows"][split].numpy()], data["perturbations"][split]
        )
    raw = family["source_selected_raw"]
    parts = {}
    at = 0
    for name, width in x.prior.WIDTHS.items():
        parts[name] = raw[:, at : at + width]
        at += width
    rows = x.axis_rows(primitive["names"], catalog)
    go = primitive["go"][rows].astype(np.float32)
    go /= np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-8)
    parts["go257"] = np.concatenate(
        (go, primitive["go_mask"][rows, None].astype(np.float32)), 1
    )
    names = ("gene_family", "corum", "go257")
    widths = {n: parts[n].shape[1] for n in names}
    fit_rows = data["split_rows"]["fit"].numpy()
    full, components = decompose(
        np.concatenate([parts[n] for n in names], 1),
        fit_rows,
        widths,
        state["family_target"],
        x.prior.c.base._clean_standardize,
    )
    replay = float((full - state["family"]).abs().max())
    reconstruction = float((sum(components.values()) - full).abs().max())
    rms = float((sum(components.values()) - full).square().mean().sqrt())
    # Partitioning a float32 ridge solve changes summation order. Retain that
    # residual in the original Family tensor instead of assigning it to a
    # biological source. Bound it on the original unit-FIT-variance scale.
    if replay > 5e-5 or reconstruction > 5e-4 or rms > 5e-5:
        raise ValueError(
            f"Family64 decomposition mismatch: {replay}, {reconstruction}, RMS={rms}"
        )
    graph = data["mechanism_graph"]
    nodes = np.asarray(graph["state_ids"])
    corum = np.array([str(v).startswith("CORUM:") for v in nodes])
    seed_node = np.asarray(graph["seed_node"])
    queries = np.asarray(graph["seed_query"])
    selected = corum[seed_node]
    report = dict(
        schema_version=1,
        source_removed="corum",
        routes=["student_query", "student_retrieval_query_and_donors"],
        retained=[
            "teacher Family64",
            "response graph Family64 proxies",
            "process memberships and readout",
            "control predictions and shift",
            "Interaction112",
        ],
        projection_refitted=False,
        output_scaling_refitted=False,
        original_student_noise_retained=True,
        numerical_replay_max_abs=replay,
        component_sum_max_abs=reconstruction,
        component_sum_rms=rms,
        original_float32_roundoff_residual_retained=True,
        source_hashes=refs,
        original_dependency_sha256=manifest["files"]["dependency"]["sha256"],
        corum_process_nodes=int(corum.sum()),
        corum_seed_edges=int(selected.sum()),
        corum_seed_queries=int(len(np.unique(queries[selected]))),
        intervention="Subtract frozen centered CORUM ridge contribution only from direct student identity.",
        HOLD_used_for_selection=False,
        full_family64_removal=False,
    )
    state["student_family"] = state["family"] - components["corum"]
    state["student_family_intervention"] = report
    for name in (
        "response_data.pt",
        "cell_pool.pt",
        "tune_truth.npz",
        "hold_truth.npz",
    ):
        if not (out / name).exists():
            os.link(source / name, out / name)
    save_tensor_file(out / "dependency.pt", state)
    updated = copy.deepcopy(manifest)
    updated["files"]["dependency"].update(
        sha256=file_sha256(out / "dependency.pt"),
        bytes=(out / "dependency.pt").stat().st_size,
    )
    updated["scope"] += (
        " Isolated frozen CORUM contribution removal from student query and retrieval only; other Family64 consumers retained."
    )
    updated["student_family_intervention"] = report
    (out / "manifest.json").write_text(json.dumps(updated, indent=2) + "\n")
    target = (
        a.root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/corum_student_isolation_20261004"
    )
    target.mkdir(parents=True, exist_ok=True)
    (target / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    save_tensor_file(target / "family_source_components.pt", components)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
