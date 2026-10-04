"""Independent sequence information and coordinate-consistent random initialization."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from rico.experiments.archive import direct_mil_ppi_dedup_heads as h

d, c, s, r = h.d, h.c, h.s, h.r
MODES = (
    "residual1_basis_learned",
    "residual1_esm0125_learned",
    "residual1_esm050_learned",
)
ORIGINAL_INIT = h.initialize
ORIGINAL_DATA = h.data
ACTIVE_OUT = None
SEQUENCE_RUN = "36305782968"
SEQUENCE_REV = "5e683c9f8e97ccb00b8ee265e63c97c9b26fd91c02553f7907e64f7ed6d700c2"


def restore_sequence(out):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef

    folder = out / "external_sequence"
    folder.mkdir()
    provider = GcsProvider(folder, s.a.BUCKET)
    snap = GcsStageResultSnapshotRef(
        kind="gcs",
        bucket=s.a.BUCKET,
        prefix="viper",
        owner="pvd232",
        workspace="rico_rebuild",
        revision=SEQUENCE_REV,
    )
    manifest = {v.path: v for v in provider.list_files(snap)}
    receipts = []
    for name in ("primitive_features.npz", "primitive_build.json"):
        entry = manifest[f"experiments/direct_mil_press_graph/{SEQUENCE_RUN}/{name}"]
        dst = folder / name
        provider.fetch_to_path(provider.file_ref(snap, entry.path), entry, dst)
        assert c.base.sha(dst) == entry.sha256
        receipts.append(
            {
                "file": str(dst.relative_to(out)),
                "source": entry.path,
                "sha256": entry.sha256,
                "bytes": entry.bytes,
            }
        )
    root = Path(
        "archive/reports/direct_mil_gap/modern_sources/modern-descriptor-sources-36305325761-1"
    )
    for name in ("source_receipts.json", "esmc_receipt.json", "alignment.json"):
        shutil.copyfile(root / name, folder / name)
    c.write(
        out / "sequence_source_receipts.json",
        {
            "snapshot": snap.model_dump(mode="json"),
            "files": receipts,
            "used": "Only the independent ESMC256 PCA and real sequence-availability indicator. All GO/PPI/composite arrays in the carrier artifact are ignored.",
            "source": "Modern refreshed UniProt sequences, pinned ESMC300M model; no response supervision in source embedding. FIT-only PCA on covered FIT sequences.",
            "not_used": [
                "GO",
                "PPI256",
                "sequence_composite",
                "shared_AG",
                "RNA_completion",
                "AlphaGenome",
            ],
        },
    )


def build_identities(out, write=True):
    if write:
        restore_sequence(out)
    receipts = c.panel.read_json(out / "sequence_source_receipts.json")
    for v in receipts["files"]:
        assert c.base.sha(out / v["file"]) == v["sha256"]
    parts, frame = d.primitive_blocks(out)
    coeff = c.load(out / "parent/fixed/response_targets.npz")["rebuilt_fit"]
    shared = c.load(out / "shared_identity.npz")
    seq = c.load(out / "external_sequence/primitive_features.npz")
    names = np.concatenate([shared["perts_" + v] for v in d.SPLITS])
    lookup = {str(n): i for i, n in enumerate(seq["names"])}
    ix = np.array([lookup[str(n)] for n in names])
    e = seq["esm"][ix].astype(np.float32)
    mask = seq["esm_mask"][ix].astype(bool)
    assert e.shape == (2057, 256)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
    assert np.all(e[~mask] == 0)
    parts["sequence257"] = np.concatenate([e, mask[:, None].astype(np.float32)], 1)
    identities = {}
    metas = {}
    for mode in MODES:
        blocks = r.NAMES if "basis" in mode else r.NAMES + ("sequence257",)
        saved = dict(d.PENALTIES)
        try:
            d.PENALTIES["sequence257"] = 0.125 if "0125" in mode else 0.5
            family, cfg = d.ridge_identity(parts, frame, coeff, blocks)
        finally:
            d.PENALTIES.clear()
            d.PENALTIES.update(saved)
        ident, residual = r.residual_identity(family, parts, 1.0)
        identities[mode] = ident
        meta = {
            "mode": mode,
            "source_blocks": blocks,
            "width": 176,
            "PPI_deduplicated": True,
            "PPI_entry_points": ["physical_ppi112"],
            "same_identity_all_three_heads": True,
            "mixed_PPI_Joung_removed": True,
            "PPI_outside_common_identity": False,
            "source_array_sha256": {n: s.array_sha(parts[n]) for n in blocks},
            "array_sha256": {v: s.array_sha(ident[v]) for v in d.SPLITS},
            "ridge": cfg,
            "sequence_coverage": {
                v: int(mask[sl].sum())
                for v, sl in zip(
                    d.SPLITS,
                    (
                        slice(0, d.NF),
                        slice(d.NF, d.NF + d.NT),
                        slice(d.NF + d.NT, None),
                    ),
                )
            },
            "residual": {
                k: v for k, v in residual.items() if k != "FIT_PPI_projection_beta"
            },
            "similarity_head": "Anchored learned176->64, initialized [I64,0]; same recipe as preceding best.",
            "student_initialization": "Function-preserving affine reparameterization of the same seeded random student on [cleanFamily64,physicalPPI112]. No trained old weights or outputs."
            if "basis" in mode
            else "Unchanged seeded176 student initializer.",
        }
        metas[mode] = meta
        if write:
            folder = out / "identities" / mode
            folder.mkdir(parents=True)
            c.save(
                folder / "identity.npz",
                **{"identity_" + v: ident[v] for v in d.SPLITS},
                **{"perts_" + v: shared["perts_" + v] for v in d.SPLITS},
            )
            c.save(folder / "residual_transform.npz", **residual)
            c.write(folder / "metadata.json", meta)
    if write:
        c.write(
            out / "source_registry.json",
            {
                "variants": metas,
                "primitive_provenance": c.panel.read_json(
                    out / "family_build_original.json"
                ),
                "sequence_source_receipts": receipts,
                "physical_PPI_source_count_per_identity": 1,
                "old_biological_model_predictions_used_as_targets": False,
                "scope": "Direct-MIL identity only; fixed control and response paths.",
            },
        )
        c.write(
            out / "family_builder_replay.json",
            {
                "source_inputs_reused": True,
                "fresh_fit_fusion": True,
                "exact_fresh_process_identity_replay_required": True,
            },
        )
    return identities


def data(out, mode):
    global ACTIVE_OUT
    ACTIVE_OUT = out
    ctx = ORIGINAL_DATA(out, mode)
    if "esm" in mode:
        ctx["hashes"]["sequence_source"] = c.base.sha(
            out / "external_sequence/primitive_features.npz"
        )
    return ctx


def initialize(width, seed):
    model = ORIGINAL_INIT(width, seed)
    if "basis" not in h.ACTIVE_MODE:
        return model
    mode = h.ACTIVE_MODE
    z = c.load(ACTIVE_OUT / "identities" / mode / "identity.npz")
    tr = c.load(ACTIVE_OUT / "identities" / mode / "residual_transform.npz")
    shared = c.load(ACTIVE_OUT / "shared_identity.npz")
    common = {v: torch.as_tensor(z["identity_" + v], device="cuda") for v in d.SPLITS}
    with torch.no_grad():
        before = {
            v: model.student(
                torch.cat(
                    [
                        common[v][:, :64],
                        torch.as_tensor(shared["ppi_" + v], device="cuda"),
                    ],
                    1,
                )
            )
            for v in d.SPLITS
        }
        layer = model.student.body[0]
        wf = layer.weight[:, :64].clone()
        wp = layer.weight[:, 64:].clone()
        beta = torch.as_tensor(
            tr["FIT_PPI_projection_beta"], device="cuda", dtype=wp.dtype
        )
        layer.weight[:, :64].copy_(wf + wp @ beta[:64].T)
        layer.weight[:, 64:].copy_(
            wp * float(tr["residual_RMS"]) / float(tr["residual_scale"])
        )
        layer.bias.add_(wp @ beta[64])
        errors = {
            v: float((model.student(common[v]) - before[v]).abs().max())
            for v in d.SPLITS
        }
        assert max(errors.values()) < 5e-5, errors
    (ACTIVE_OUT / "initialization_checks").mkdir(exist_ok=True)
    c.write(
        ACTIVE_OUT / "initialization_checks" / f"{mode}_s{seed}.json",
        {
            "seed": seed,
            "max_abs_initial_query_error_by_split": errors,
            "tolerance": 5e-5,
            "old_trained_weights_or_outputs_used": False,
            "identity": "W_F_new=W_F+W_P*B_F^T; W_R_new=W_P*RMS/scale; bias_new=bias+W_P*B_intercept. Same random initial function in new coordinates.",
        },
    )
    return model


def prepare(args):
    h.prepare(args)
    p = c.panel.read_json(args.out / "protocol.json")
    p.update(
        previous_probe_run="36368494964",
        previous_probe_viper="0596def31212544e8a44c554bc948c4168a4b7e345af15fa729d4b2c1c94cf52",
        hypotheses=[
            "Preserve seeded student function when changing input coordinates",
            "Add one independent verified modern sequence prior at penalties0.125/0.5",
        ],
        sequence_source="Refreshed UniProt + pinned ESMC300M, independently FIT-PCA256; availability indicator. No PPI or composite source used.",
        initialization="Unchanged seeded student for sequence probes; explicitly verified random-function-preserving reparameterization only for basis probe. No old trained outputs as targets.",
    )
    c.write(args.out / "protocol.json", p)


def install():
    h.MODES = MODES
    h.install()
    d.build_identities = build_identities
    d.data = data
    d.initialize = initialize
    h.data = data
    h.initialize = initialize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "train", "evaluate", "verify"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    c.base.seed_all(d.SEED)
    install()
    {"prepare": prepare, "train": h.train, "evaluate": d.evaluate, "verify": h.verify}[
        args.phase
    ](args)


if __name__ == "__main__":
    main()
