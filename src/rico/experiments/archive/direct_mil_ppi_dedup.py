"""PPI enters the Direct-MIL identity once; retrain all dependent biological heads.

Family source arrays are pinned, materialized modern prior derivatives. New
identity targets are FIT responses, never predictions from the old biological
model. Frozen controls and teacher privileged response preprocessing are kept.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rico.experiments.archive import direct_mil_shared_family_tune as s
from rico.experiments.archive.clean_mil_behavior_distill import _fit_standardize
from rico.priors.family64 import Family64Config, _grouped_ridge_predictions

c = s.c
SPLITS = s.SPLITS
NF, NT = 1427, 357
SEED = 123460
ROOT_RUN = "36365010576"
ROOT_REV = "78c7cd6896861bd4261605cb399b91956ba2fa8a028bb6b73c447f1ff18bffb8"
VARIANTS = (
    "drop_append_diagnostic",
    "spectral_family64",
    "physical_family64",
    "split_identity176",
)
EPOCHS = (8, 16, 20)
WIDTHS = {"gene_family": 8810, "ppi_spectral": 128, "grn_ppr_src": 256, "corum": 128}
PENALTIES = {
    "gene_family": 1.0,
    "ppi_spectral": 0.125,
    "grn_ppr_src": 1.0,
    "corum": 1.0,
    "physical_ppi112": 0.125,
}


def restore_root(args):
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef

    snap = GcsStageResultSnapshotRef(
        kind="gcs",
        bucket=s.a.BUCKET,
        prefix="viper",
        owner="pvd232",
        workspace="rico_rebuild",
        revision=ROOT_REV,
    )
    provider = GcsProvider(args.out, s.a.BUCKET)
    manifest = {v.path: v for v in provider.list_files(snap)}
    receipts = []
    for rel in [
        "results.json",
        "protocol.json",
        "runner_verification.json",
        f"checkpoints/s{SEED}_e20.pt",
    ] + [f"arms/e20_t20_f4_s{SEED}/{v}.npz" for v in SPLITS]:
        entry = manifest[f"experiments/direct_mil_press_graph/{ROOT_RUN}/{rel}"]
        dst = args.out / "root" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        source = (
            s.a.R.parent.parent
            / "direct_mil_shared_family_tune"
            / f"{ROOT_RUN}-1"
            / rel
        )
        if source.exists():
            assert c.base.sha(source) == entry.sha256
            os.link(source, dst)
        else:
            provider.fetch_to_path(provider.file_ref(snap, entry.path), entry, dst)
        assert c.base.sha(dst) == entry.sha256
        receipts.append(
            {
                "relative_path": str(dst.relative_to(args.out)),
                "sha256": entry.sha256,
                "bytes": entry.bytes,
                "viper_path": entry.path,
                "snapshot": snap.model_dump(mode="json"),
            }
        )
    c.write(args.out / "root_source_receipts.json", receipts)
    d = s.data(args.out)
    model = c.gap.pinned.initialize("baseline", SEED, d["device"])
    model.load_state_dict(
        torch.load(
            args.out / "root/checkpoints" / f"s{SEED}_e20.pt",
            map_location="cuda",
            weights_only=False,
        )["state_dict"]
    )
    model.eval()
    pred, _ = s.predict(model, d, 0.2, 4.0)
    for v in SPLITS:
        for k, value in c.load(
            args.out / "root/arms" / f"e20_t20_f4_s{SEED}" / (v + ".npz")
        ).items():
            np.testing.assert_array_equal(pred[v][k], value)
    c.write(
        args.out / "selected_root_replay.json",
        {
            "verified": True,
            "maximum_absolute_error": 0.0,
            "canonical_HOLD": 0.5904459244526614,
            "canonical_TUNE": 0.3660681703799816,
            "root_run": ROOT_RUN,
            "root_viper_revision": ROOT_REV,
        },
    )


def primitive_blocks(out):
    z = c.load(out / "parent/fixed/family.npz")
    raw = z["source_selected_raw"]
    parts = {}
    start = 0
    for name, width in WIDTHS.items():
        parts[name] = raw[:, start : start + width]
        start += width
    assert start == raw.shape[1] and len(raw) == 2057
    ident = c.load(out / "shared_identity.npz")
    parts["physical_ppi112"] = np.concatenate([ident["ppi_" + v] for v in SPLITS])
    return parts, z


def ridge_identity(parts, frame, coeff, names, scale=100000.0):
    widths = {n: parts[n].shape[1] for n in names}
    raw = np.concatenate([parts[n] for n in names], 1)
    xf, xq = c.base._clean_standardize(raw[:NF], raw[NF:], widths)
    cfg = Family64Config(
        source_names=tuple(names),
        dimensions=64,
        penalties={n: PENALTIES[n] for n in names},
        ridge_scale=scale,
        target_mode="direct_whiten_svd64",
        refit_scope="fit_only",
        compute_device="cuda",
    )
    target = np.asarray(
        ((coeff - frame["rebuilt_target_mean"]) @ frame["rebuilt_target_basis"])
        / frame["rebuilt_target_scale"],
        np.float32,
    )
    pred = _grouped_ridge_predictions(
        {"fit": xf, "query": xq}, {"fit": target}, widths, cfg
    )
    mean = pred["fit"].mean(0, keepdims=True)
    std = np.maximum(pred["fit"].std(0, keepdims=True), 1e-6)
    f = np.asarray(1.4 * (pred["fit"] - mean) / std, np.float32)
    q = np.asarray(1.4 * (pred["query"] - mean) / std, np.float32)
    rows = _fit_standardize(f, q[:NT], q[NT:])
    return dict(zip(SPLITS, rows)), cfg.model_dump(mode="json")


def build_identities(out, write=True):
    parts, frame = primitive_blocks(out)
    coeff = c.load(out / "parent/fixed/response_targets.npz")["rebuilt_fit"]
    original = c.load(out / "shared_identity.npz")
    reconstructed, _ = ridge_identity(parts, frame, coeff, tuple(WIDTHS))
    errors = {
        v: float(np.max(np.abs(reconstructed[v] - original["family_" + v])))
        for v in SPLITS
    }
    assert max(errors.values()) < 2e-5, errors
    gf, _ = ridge_identity(parts, frame, coeff, ("gene_family", "corum"))
    identities = {}
    metadata = {}
    for mode in VARIANTS:
        if mode == "drop_append_diagnostic":
            ident = {v: original["family_" + v] for v in SPLITS}
            cfg = None
            names = tuple(WIDTHS)
        elif mode == "spectral_family64":
            names = ("gene_family", "ppi_spectral", "corum")
            ident, cfg = ridge_identity(parts, frame, coeff, names)
        elif mode == "physical_family64":
            names = ("gene_family", "physical_ppi112", "corum")
            ident, cfg = ridge_identity(parts, frame, coeff, names)
        else:
            names = ("gene_family", "corum", "physical_ppi112")
            cfg = {
                "non_PPI_family_sources": ["gene_family", "corum"],
                "ridge_scale": 100000.0,
                "PPI_component_scale": 1.0,
            }
            ident = {
                v: np.concatenate([gf[v], original["ppi_" + v]], 1).astype(np.float32)
                for v in SPLITS
            }
        identities[mode] = ident
        meta = {
            "mode": mode,
            "source_blocks": names,
            "width": ident["fit"].shape[1],
            "config": cfg,
            "PPI_deduplicated": mode != "drop_append_diagnostic",
            "PPI_entry_points": (
                ["ppi_spectral", "PPI/Joung source (internal duplication retained)"]
                if mode == "drop_append_diagnostic"
                else [
                    "ppi_spectral" if mode == "spectral_family64" else "physical_ppi112"
                ]
            ),
            "mixed_PPI_Joung_removed": mode != "drop_append_diagnostic",
            "PPI_outside_common_identity": False,
            "same_identity_all_three_heads": True,
            "FIT_only_response_supervision": True,
            "response_supervision": "Direct centered FIT SVD64 of restored response210; same pinned basis/mean/scale as shared-family root.",
            "array_sha256": {v: s.array_sha(ident[v]) for v in SPLITS},
            "source_array_sha256": {n: s.array_sha(parts[n]) for n in names},
            "split_identity_note": "PPI112 is a single component of one shared176 input to teacher, student and similarity; the accompanying64 is fitted from gene_family+CORUM only."
            if mode == "split_identity176"
            else None,
        }
        metadata[mode] = meta
        if write:
            folder = out / "identities" / mode
            folder.mkdir(parents=True)
            c.save(
                folder / "identity.npz",
                **{"identity_" + v: ident[v] for v in SPLITS},
                **{"perts_" + v: original["perts_" + v] for v in SPLITS},
            )
            c.write(folder / "metadata.json", meta)
    if write:
        c.write(
            out / "family_builder_replay.json",
            {"maximum_absolute_error_by_split": errors, "tolerance": 2e-5},
        )
        c.write(
            out / "source_registry.json",
            {
                "materialized_sources": "Primitive prior arrays retained in the pinned modern Family64 builder, plus the corrected physical-PPI PCA112 from the same root. Rebuilt fusion, not new raw downloads.",
                "source_metadata": c.panel.read_json(
                    out / "family_build_original.json"
                ),
                "variants": metadata,
                "scope": "Deduplicate physical PPI within the Direct-MIL biological identity. Fixed control predictor and privileged response preprocessing are outside this intervention.",
                "no_teacher_or_student_distillation_from_old_predictor": True,
                "source_files_hashes": {
                    "family.npz": c.base.sha(out / "parent/fixed/family.npz"),
                    "shared_identity.npz": c.base.sha(out / "shared_identity.npz"),
                },
            },
        )
    return identities


def prepare(args):
    s.prepare(args)
    restore_root(args)
    src = Path(
        "archive/reports/direct_mil_gap/aligned_population/aligned-population-36296604190-1/family_build.json"
    )
    shutil.copyfile(src, args.out / "family_build_original.json")
    meta = c.panel.read_json(src)
    assert meta["widths"] == WIDTHS and meta["config"]["source_names"] == list(WIDTHS)
    build_identities(args.out)
    c.write(
        args.out / "identity_contract.json",
        {
            "scope": "Each variant has one saved common identity for student, teacher biological input and donor similarity.",
            "variants": {
                mode: c.panel.read_json(
                    args.out / "identities" / mode / "metadata.json"
                )
                for mode in VARIANTS
            },
            "root_identity_file": "shared_identity.npz (baseline replay and primitive PPI112 extraction only)",
        },
    )
    root_pin = Path("configs/frozen_direct_mil_shared_family_candidate_2026-09-28.json")
    shutil.copyfile(root_pin, args.out / "root_candidate.json")
    c.write(
        args.out / "protocol.json",
        {
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
            "root_run": ROOT_RUN,
            "root_revision": ROOT_REV,
            "variants": VARIANTS,
            "canonical_seed": SEED,
            "student_epochs": EPOCHS,
            "teacher_epoch": 25,
            "fixed": "Response210 basis, targets, donor values, decoder, cluster controls, ctrl19, gene shift; old FIT teacher cell bags/frame/objective; T0.2 and family4 scorer, student loss/optimizer.",
            "source_goal": "One PPI entry into a shared biological identity used by teacher conditioning, student and similarity. Drop-append-only is a labeled incomplete diagnostic.",
            "initialization": "Same seeded student blueprint;64-wide arms copy original first64 input weights. Teacher64 init unchanged; teacher176 replaces only query input linear under seed123471, preserving every other original initialized tensor.",
            "learning": "Every changed teacher fits anew on observed FIT targets using the selected identity. No saved old teacher/student outputs are regression targets.",
            "selection": "User-authorized HOLD development screen; TUNE broad consistency check, not tiny-difference ranking. Confirm promising clean candidates over paired seeds.",
            "FIT_used_for_parameter_fitting": True,
            "TUNE_used_for_parameter_fitting": False,
            "HOLD_used_for_parameter_fitting": False,
            "FIT_plus_TUNE_refit": False,
            "HOLD_is_independent_test": False,
            "all_predictions_frozen_before_this_HOLD_evaluation": True,
            "population_contract": "historical_treated_current_controls_v1",
        },
    )


def train_teacher(
    out, mode, *, response_frame="current", teacher_inputs_path=None, teacher_epochs=25
):
    folder = out / "teachers" / mode
    folder.mkdir(parents=True)
    ident = c.load(out / "identities" / mode / "identity.npz")
    if mode == "drop_append_diagnostic":
        source = out / "parent" / s.TEACHER
        for n in ("teacher.pt", "keys.npz"):
            shutil.copyfile(source / n, folder / n)
        c.write(
            folder / "metadata.json",
            {"reused_root_teacher": True, "identity_width": 64, "epoch": 25},
        )
        return
    response = c.load(out / "parent/fixed/response_targets.npz")
    inp = c.load(
        teacher_inputs_path or out / "parent/archive/36304741914/teacher_inputs.npz"
    )
    f = response[response_frame + "_fit"]
    width = ident["identity_fit"].shape[1]
    assert response_frame in ("current", "rebuilt")
    bags = inp["old_bags" if response_frame == "current" else "new_bags"]
    bundle = SimpleNamespace(
        identity={"fit": ident["identity_fit"]},
        bags_fit=bags,
        masks_fit=inp["masks"],
        coeff={"fit": f},
        coefficient_mean=f.mean(0, keepdims=True),
        coefficient_std=np.maximum(f.std(0, keepdims=True), 1e-6),
        decoder=response["decoder_" + response_frame],
        matched_fit=response[
            "matched_current_fit"
            if response_frame == "current"
            else "matched_restored_fit"
        ],
    )
    original = c.base.PrivilegedTeacher
    old_epochs = c.base.TEACHER_EPOCHS
    captured = {}

    class Observed(original):
        def __init__(self, identity_dim, latent_dim):
            super().__init__(64, latent_dim)
            if identity_dim != 64:
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(123471)
                    previous = self.identity_query[0]
                    expanded = nn.Linear(identity_dim, previous.out_features)
                    if globals().get("PRESERVE_QUERY_CORE", False):
                        with torch.no_grad():
                            expanded.weight.zero_()
                            expanded.weight[:, :64].copy_(previous.weight)
                            expanded.bias.copy_(previous.bias)
                    self.identity_query[0] = expanded
            self.observed_epoch = 0
            self.capture_pending = False

        def train(self, mode=True):
            result = super().train(mode)
            if mode:
                self.observed_epoch += 1
                self.capture_pending = True
            elif getattr(self, "capture_pending", False):
                self.capture_pending = False
                if self.observed_epoch == teacher_epochs:
                    captured["state"] = {
                        k: v.detach().cpu().clone()
                        for k, v in self.state_dict().items()
                    }
            return result

    c.base.PrivilegedTeacher = Observed
    c.base.TEACHER_EPOCHS = teacher_epochs
    try:
        _, _, metadata = c.base.teacher_bank(bundle, torch.device("cuda"))
    finally:
        c.base.PrivilegedTeacher = original
        c.base.TEACHER_EPOCHS = old_epochs
    torch.save(
        {
            "state_dict": captured["state"],
            "epoch": teacher_epochs,
            "identity_width": width,
        },
        folder / "teacher.pt",
    )
    model = original(width, 128).cuda()
    model.load_state_dict(captured["state"])
    model.eval()
    keys, _ = c.tp.teacher_forward(
        model,
        {"family_fit": ident["identity_fit"]},
        {"bags": bags, "masks": inp["masks"]},
    )
    c.save(folder / "keys.npz", keys=keys)
    c.save(folder / "query.npz", query=ident["identity_fit"])
    c.write(
        folder / "metadata.json",
        {
            "identity_width": width,
            "epoch": teacher_epochs,
            "teacher_training_metadata": metadata,
            "state": f"Exact epoch{teacher_epochs}, original routine FIT-best return ignored.",
            "identity_sha256": s.array_sha(ident["identity_fit"]),
            "checkpoint_sha256": c.base.sha(folder / "teacher.pt"),
            "keys_sha256": c.base.sha(folder / "keys.npz"),
        },
    )
    print("DEDUP_TEACHER_DONE", mode, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def data(out, mode):
    d = s.data(out)
    z = c.load(out / "identities" / mode / "identity.npz")
    ident = {v: torch.as_tensor(z["identity_" + v], device="cuda") for v in SPLITS}
    for v in SPLITS:
        np.testing.assert_array_equal(d["perts"][v], z["perts_" + v])
    d.update(
        legacy=ident,
        student_features=ident,
        similarity=ident,
        keys=F.normalize(
            torch.as_tensor(
                c.load(out / "teachers" / mode / "keys.npz")["keys"], device="cuda"
            ),
            dim=1,
        ),
    )
    d["hashes"] = {
        **d["hashes"],
        "active_identity": c.base.sha(out / "identities" / mode / "identity.npz"),
        "active_teacher": c.base.sha(out / "teachers" / mode / "teacher.pt"),
        "active_keys": c.base.sha(out / "teachers" / mode / "keys.npz"),
    }
    assert d["legacy"] is d["student_features"] is d["similarity"]
    return d


def initialize(width, seed):
    model = c.gap.pinned.initialize("baseline", seed, torch.device("cuda"))
    if width != 176:
        old = model.body[0]
        new = nn.Linear(width, old.out_features).cuda()
        with torch.no_grad():
            new.weight.copy_(old.weight[:, :width])
            new.bias.copy_(old.bias)
        model.body[0] = new
    return model


def record(args, model, d, mode, seed, epoch, history):
    arm = f"{mode}_e{epoch}_s{seed}"
    folder = args.out / "arms" / arm
    folder.mkdir(parents=True)
    model.eval()
    pred, diag = s.predict(model, d, 0.2, 4.0)
    for v in SPLITS:
        c.save(folder / (v + ".npz"), **pred[v])
    width = d["student_features"]["fit"].shape[1]
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "seed": seed,
            "epoch": epoch,
            "input_width": width,
            "mode": mode,
        },
        folder / "model.pt",
    )
    truth = c.load(args.out / "parent/labels/tune.npz")
    with torch.no_grad():
        losses = {
            v: c.pop.numeric_terms(c.a.learning.terms(model, d, v, {}))
            for v in ("fit", "tune")
        }
    row = {
        "arm": arm,
        "mode": mode,
        "seed": seed,
        "student_epoch": epoch,
        "input_width": width,
        "temperature": 0.2,
        "family_weight": 4.0,
        "tune_PD": float(
            c.panel.pearson_delta(pred["tune"]["gene_delta"], truth["gene_delta"])
        ),
        "coefficient_row_correlation": {
            v: float(
                c.panel.pearson_rows(
                    pred[v]["coefficients"], d["targets"][v].cpu().numpy()
                ).mean()
            )
            for v in ("fit", "tune")
        },
        "teacher_alignment_fit": float(
            F.cosine_similarity(
                torch.as_tensor(pred["fit"]["student_query"], device="cuda"),
                d["keys"],
                dim=1,
            ).mean()
        ),
        "teacher_alignment_tune": None,
        "collapse": c.a.frozen.collapse_statistics(model, d),
        "retrieval": diag,
        "loss_terms": losses,
        "history": list(history),
        "checkpoint_sha256": c.base.sha(folder / "model.pt"),
        "hold_prediction_sha256": c.base.sha(folder / "hold.npz"),
        "input_artifact_hashes": d["hashes"],
        "source_commit": os.environ["GITHUB_SHA"],
        "github_run_id": os.environ["GITHUB_RUN_ID"],
        "changed_components": [
            "common_biological_identity",
            "teacher_biological_conditioning",
            "student_inputs",
        ],
        "teacher_retrained": mode != "drop_append_diagnostic",
        "student_retrained": True,
        "PPI_deduplicated": mode != "drop_append_diagnostic",
        "shared_identity_all_heads": True,
        "legality": {
            "FIT_used_for_parameter_fitting": True,
            "TUNE_used_for_parameter_fitting": False,
            "HOLD_used_for_parameter_fitting": False,
            "FIT_plus_TUNE_refit": False,
            "HOLD_used_for_selection": True,
            "HOLD_is_independent_test": False,
        },
    }
    c.write(folder / "metrics_before_HOLD.json", row)
    print("DEDUP_TUNE", arm, row["tune_PD"], flush=True)
    return row


def train(args):
    s.a.b.guard()
    rows = []
    for mode in VARIANTS:
        train_teacher(args.out, mode)
        d = data(args.out, mode)
        model = initialize(d["student_features"]["fit"].shape[1], SEED)
        opt = torch.optim.AdamW(
            model.parameters(), lr=c.base.LR, weight_decay=c.base.WD, fused=True
        )
        gen = torch.Generator(device="cuda").manual_seed(SEED + 29)
        history = []
        for epoch in range(1, max(EPOCHS) + 1):
            model.train()
            order = torch.randperm(NF, generator=gen, device="cuda")
            for start in range(0, NF, c.base.BATCH):
                loss = c.a.learning.terms(
                    model, d, "fit", {}, order[start : start + c.base.BATCH]
                )
                assert torch.isfinite(loss[0])
                opt.zero_grad(set_to_none=True)
                loss[0].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), c.base.GRAD_CLIP, error_if_nonfinite=True
                )
                opt.step()
            model.eval()
            with torch.no_grad():
                history.append(
                    {
                        "epoch": epoch,
                        **{
                            v: c.pop.numeric_terms(c.a.learning.terms(model, d, v, {}))
                            for v in ("fit", "tune")
                        },
                    }
                )
            if epoch in EPOCHS:
                rows.append(record(args, model, d, mode, SEED, epoch, history))
        c.write(args.out / "metrics_before_HOLD.json", rows)
        del model, opt, d
        gc.collect()
        torch.cuda.empty_cache()
    c.write(
        args.out / "prediction_freeze.json",
        {
            "all_predictions_frozen": True,
            "HOLD_truth_opened_for_new_predictions": False,
            "HOLD_development_selection_authorized": True,
            "prediction_hashes": {r["arm"]: r["hold_prediction_sha256"] for r in rows},
        },
    )


def evaluate(args):
    s.a.b.guard()
    rows = c.panel.read_json(args.out / "metrics_before_HOLD.json")
    freeze = c.panel.read_json(args.out / "prediction_freeze.json")
    truth = c.load(args.out / "parent/labels/hold.npz")
    for r in rows:
        p = args.out / "arms" / r["arm"] / "hold.npz"
        assert c.base.sha(p) == freeze["prediction_hashes"][r["arm"]]
        z = c.load(p)
        np.testing.assert_array_equal(z["perts"], truth["perts"])
        pd = float(c.panel.pearson_delta(z["gene_delta"], truth["gene_delta"]))
        r.update(
            step02_hold_PD=pd,
            step03_hold_PD=pd,
            query_only_hold_PD=float(
                c.panel.pearson_delta(z["gene_delta_q_only"], truth["gene_delta"])
            ),
            delta_HOLD=pd - 0.5904459244526614,
        )
        print("DEDUP_HOLD", r["arm"], r["tune_PD"], pd, flush=True)
    eligible = [
        r
        for r in rows
        if r["PPI_deduplicated"] and r["tune_PD"] >= 0.3660681703799816 - 0.005
    ]
    best = max(eligible, key=lambda r: r["step03_hold_PD"]) if eligible else None
    c.write(args.out / "results.json", rows)
    c.write(
        args.out / "summary.json",
        {
            "canonical_root_HOLD": 0.5904459244526614,
            "canonical_root_TUNE": 0.3660681703799816,
            "selected_clean_arm": None if best is None else best["arm"],
            "canonical_clean_HOLD": None if best is None else best["step03_hold_PD"],
            "all_arms": {
                r["arm"]: {
                    "TUNE": r["tune_PD"],
                    "HOLD": r["step03_hold_PD"],
                    "PPI_deduplicated": r["PPI_deduplicated"],
                }
                for r in rows
            },
            "selection_uses_HOLD": True,
            "three_seed_confirmation_pending": True,
        },
    )


def verify(args):
    s.a.b.guard()
    ident = build_identities(args.out, write=False)
    teacher_errors = {}
    inp = c.load(args.out / "parent/archive/36304741914/teacher_inputs.npz")
    for mode in VARIANTS:
        saved = c.load(args.out / "identities" / mode / "identity.npz")
        for v in SPLITS:
            np.testing.assert_array_equal(ident[mode][v], saved["identity_" + v])
        model = c.base.PrivilegedTeacher(saved["identity_fit"].shape[1], 128).cuda()
        model.load_state_dict(
            torch.load(
                args.out / "teachers" / mode / "teacher.pt",
                map_location="cuda",
                weights_only=False,
            )["state_dict"]
        )
        model.eval()
        keys, _ = c.tp.teacher_forward(
            model,
            {"family_fit": saved["identity_fit"]},
            {"bags": inp["old_bags"], "masks": inp["masks"]},
        )
        np.testing.assert_array_equal(
            keys, c.load(args.out / "teachers" / mode / "keys.npz")["keys"]
        )
        teacher_errors[mode] = 0.0
    for r in c.panel.read_json(args.out / "results.json"):
        folder = args.out / "arms" / r["arm"]
        assert c.base.sha(folder / "model.pt") == r["checkpoint_sha256"]
        d = data(args.out, r["mode"])
        assert d["hashes"] == r["input_artifact_hashes"]
        model = initialize(r["input_width"], r["seed"])
        model.load_state_dict(
            torch.load(folder / "model.pt", map_location="cuda", weights_only=False)[
                "state_dict"
            ]
        )
        model.eval()
        pred, _ = s.predict(model, d, 0.2, 4.0)
        for v in SPLITS:
            for k, value in c.load(folder / (v + ".npz")).items():
                np.testing.assert_array_equal(pred[v][k], value)
    c.write(
        args.out / "runner_verification.json",
        {
            "verified": True,
            "maximum_absolute_error": 0.0,
            "teacher_errors": teacher_errors,
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
            "scope": "Primitive arrays -> fresh ridge identities -> teacher FIT keys -> all12 student predictions; exact fresh-process replay. Root candidate also exact.",
            "all_completed_HOLD_arms_reported": True,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "train", "evaluate", "verify"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    c.base.seed_all(SEED)
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
