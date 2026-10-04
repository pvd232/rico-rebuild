"""Close the matched old-branch Family64 alignment comparison on Actions/L4.

Seven exact archived arms already answer both alignment directions. Replay
them and fit only the two missing student seeds for the old-Family64 direction.
Teacher biology is the sole changed teacher input in the other direction;
its cells, response projection/normalization, targets, seed and epoch stay old.
PPI112 duplication is explicitly retained for this isolated comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rico.experiments.archive import direct_mil_crossfit_baseline as b

c, R = b.c, b.ROOT
SPLITS = ("fit", "tune", "hold")
SEEDS = (123460, 123461, 123462)
VARIANTS = ("mixed_reference", "align_to_old_family", "align_to_rebuilt_family")
MEAN_REFERENCE = 0.5885736509321547
BUCKET = "mantra-mlfg-prod-uscentral1-8e7a"
ARCHIVES = {
    "36301383781": (
        "028200a748566f3d3096d3736bb230fdfef9c74180046c6cdf857d6e0c8024cf",
        "teacher_checkpoint/teacher-checkpoint-36301383781-1",
    ),
    "36304741914": (
        "acd8e8a9714c117388b822efa0e94c6de185866ccd4d0ae9e8746f2952b80081",
        "teacher_interactions/teacher-interactions-36304741914-1",
    ),
    "36296604190": (
        "2a03581f8c8ac5de6627da7a430f56f69197ea480636aa35f05968627e935195",
        "aligned_population/aligned-population-36296604190-1",
    ),
}
FIXED = {
    "features.npz": (
        c.panel.CACHE / "features.npz",
        "1968047921d09301cd68898d4e5793c8ca133354ac24a771718712289a0bfe69",
    ),
    "teacher_keys.npy": (
        c.panel.CACHE / "teacher_keys.npy",
        "e3e36cb29c2544cf00d732bdd22c666cbc2c4736cb01d710972948a799ebedac",
    ),
    "family.npz": (
        R / "family.npz",
        "e012da7abb71ad96ce67fc316ee3633572803dee81457a450058e29389654ab8",
    ),
    "response_targets.npz": (
        R / "response_targets.npz",
        "5f4218035d4034dae0ee5b2971b2d911201ffe27fddbf5dffa5c0e0edb7d2cdd",
    ),
    "decoder.npz": (
        R / "models/decoder.npz",
        "2ad2b1cfe949a203f8f1a357470304a1085b3e0bac241be129f3ab12ac6be113",
    ),
    "shifts.npz": (
        R / "models/shifts.npz",
        "925585cea4df4cdee33fabea63ebeae733226bd3978ba10ddd6e234462a460e4",
    ),
}
CHANGES = {
    "mixed_reference": [],
    "align_to_old_family": [
        "student.Family64: rebuilt -> old",
        "similarity.Family64: rebuilt -> old",
    ],
    "align_to_rebuilt_family": [
        "teacher.Family64_conditioning: old -> rebuilt; retrained teacher25 and student16"
    ],
}


def restore(out, run, wanted):
    """Restore only listed files, with exact membership in the pinned manifest."""
    from viper.gcs import GcsProvider
    from viper.references import GcsStageResultSnapshotRef

    revision, _ = ARCHIVES[run]
    snap = GcsStageResultSnapshotRef(
        kind="gcs",
        bucket=BUCKET,
        prefix="viper",
        owner="pvd232",
        workspace="rico_rebuild",
        revision=revision,
    )
    provider = GcsProvider(out, BUCKET)
    prefix = f"experiments/direct_mil_press_graph/{run}/"
    files = {x.path: x for x in provider.list_files(snap)}
    assert len(wanted) == len(set(wanted))

    def one(name):
        entry = files[prefix + name]
        dest = out / "archive" / run / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            provider.fetch_to_path(provider.file_ref(snap, entry.path), entry, dest)
        assert dest.stat().st_size == entry.bytes and c.base.sha(dest) == entry.sha256
        return {
            "local": str(dest.relative_to(out)),
            "sha256": entry.sha256,
            "bytes": entry.bytes,
            "path": entry.path,
            "snapshot": snap.model_dump(mode="json"),
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(one, wanted))


def archived_specs():
    rows = []
    for seed in SEEDS:
        rows.append(("mixed_reference", seed, "36301383781", f"old_teacher_s{seed}"))
    rows.append(("align_to_old_family", 123460, "36296604190", "response_s123460_e16"))
    for seed in SEEDS:
        rows.append(
            (
                "align_to_rebuilt_family",
                seed,
                "36304741914",
                f"old_projection_targets_s{seed}",
            )
        )
    return rows


def reference_row(out, run, arm):
    rows = c.panel.read_json(out / "archive" / run / "results.json")
    found = [x for x in rows if x["arm"] == arm]
    assert len(found) == 1
    return found[0]


def data(out, variant):
    z = c.load(out / "fixed/features.npz")
    family = c.load(out / "fixed/family.npz")
    response = c.load(out / "fixed/response_targets.npz")
    t = lambda x: torch.as_tensor(x, device="cuda")
    legacy = {}
    for split in SPLITS:
        np.testing.assert_array_equal(
            z["perts_" + split].astype(str), family["perts_" + split].astype(str)
        )
        raw = z["input_" + split]
        assert raw.shape == (len(z["perts_" + split]), 176)
        new = (
            raw
            if variant == "align_to_old_family"
            else np.concatenate([family["family_" + split], raw[:, 64:]], axis=1)
        )
        np.testing.assert_array_equal(new[:, 64:], raw[:, 64:])
        legacy[split] = t(new)
    if variant == "align_to_rebuilt_family":
        teacher = out / "archive/36304741914/teachers/old_projection_targets"
        keys = c.load(teacher / "keys.npz")["keys"]
    else:
        teacher = out / "archive/36301383781/archived_teacher"
        keys = np.load(out / "fixed/teacher_keys.npy", allow_pickle=False)
    decoder = c.load(out / "fixed/decoder.npz")["decoder"]
    np.testing.assert_array_equal(decoder, response["decoder_rebuilt"])
    hashes = {name: c.base.sha(out / "fixed" / name) for name in FIXED}
    hashes.update(
        teacher_checkpoint=c.base.sha(teacher / "teacher.pt"),
        active_teacher_keys=c.base.sha(teacher / "keys.npz")
        if variant == "align_to_rebuilt_family"
        else c.base.sha(out / "fixed/teacher_keys.npy"),
        teacher_input_bundle=c.base.sha(out / "archive/36304741914/teacher_inputs.npz"),
    )
    return {
        "device": torch.device("cuda"),
        "legacy": legacy,
        "perts": {sp: z["perts_" + sp].astype(str) for sp in SPLITS},
        "keys": F.normalize(t(keys), dim=1),
        "memory": t(response["rebuilt_fit"]),
        "targets": {sp: t(response["rebuilt_" + sp]) for sp in ("fit", "tune")},
        "teacher_tune": None,
        "decoder": decoder,
        "shifts": c.load(out / "fixed/shifts.npz"),
        "hashes": hashes,
    }


def load_student(folder, seed, d):
    model = c.gap.pinned.initialize("baseline", seed, d["device"])
    model.load_state_dict(
        torch.load(folder / "model.pt", map_location="cuda", weights_only=False)[
            "state_dict"
        ]
    )
    return model.eval()


def prediction_parity(model, d, folder):
    predictions, _ = c.pop.predict(model, d)
    errors = {}
    for split in SPLITS:
        for key, saved in c.load(folder / (split + ".npz")).items():
            np.testing.assert_array_equal(predictions[split][key], saved)
            if saved.dtype.kind in "fc":
                errors[split + "/" + key] = float(
                    np.max(np.abs(predictions[split][key] - saved))
                )
    return max(errors.values()), errors


def teacher_parity(out):
    """Forward both pinned teachers through their exact original FIT bags."""
    c.base.seed_all(123460)
    x = c.load(out / "archive/36304741914/teacher_inputs.npz")
    z = c.load(out / "fixed/features.npz")
    family = c.load(out / "fixed/family.npz")
    np.testing.assert_array_equal(x["identity_old"], z["input_fit"][:, :64])
    np.testing.assert_array_equal(x["identity_new"], family["family_fit"])
    original_checkpoint = torch.load(
        out / "archive/36301383781/archived_teacher/teacher.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert original_checkpoint["metadata"]["best_epoch"] == 25
    original = original_checkpoint["state_dict"]
    replay = torch.load(
        out / "archive/36304741914/teachers/original_replay/teacher.pt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    assert original.keys() == replay.keys()
    for key in original:
        torch.testing.assert_close(original[key], replay[key], rtol=0, atol=0)
    report = {
        "archived_original_vs_reconstructed_parameter_max_error": 0.0,
        "teachers": {},
    }
    for name, identity in [
        ("original_replay", "identity_old"),
        ("old_projection_targets", "identity_new"),
    ]:
        folder = out / "archive/36304741914/teachers" / name
        metadata = c.panel.read_json(folder / "metadata.json")
        assert metadata["epoch"] == 25
        assert metadata["spec"] == (
            [0, 0, 0] if name == "original_replay" else [1, 0, 0]
        )
        assert c.base.sha(folder / "teacher.pt") == metadata["checkpoint_sha256"]
        assert c.base.sha(folder / "keys.npz") == metadata["keys_sha256"]
        model = c.base.PrivilegedTeacher(64, 128).to("cuda")
        model.load_state_dict(
            torch.load(folder / "teacher.pt", map_location="cuda", weights_only=False)[
                "state_dict"
            ]
        )
        model.eval()
        keys, _ = c.tp.teacher_forward(
            model,
            {"family_fit": x[identity]},
            {"bags": x["old_bags"], "masks": x["masks"]},
        )
        np.testing.assert_array_equal(keys, c.load(folder / "keys.npz")["keys"])
        if name == "original_replay":
            np.testing.assert_array_equal(
                keys, np.load(out / "fixed/teacher_keys.npy", allow_pickle=False)
            )
        report["teachers"][name] = {
            "key_max_error": 0.0,
            "spec": metadata["spec"],
            "teacher_checkpoint_sha256": metadata["checkpoint_sha256"],
            "keys_sha256": metadata["keys_sha256"],
        }
    return report


def prepare(args):
    b.guard()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "fixed").mkdir()
    (args.out / "code").mkdir()
    for name, (source, expected) in FIXED.items():
        assert c.base.sha(source) == expected, name
        shutil.copyfile(source, args.out / "fixed" / name)
    wanted = {run: ["results.json", "runner_verification.json"] for run in ARCHIVES}
    wanted["36301383781"] += [
        "archived_teacher/teacher.pt",
        "archived_teacher/teacher_metadata.json",
    ]
    wanted["36304741914"] += [
        "teacher_inputs.npz",
        "code/direct_mil_teacher_closure.py",
        "code/direct_mil_teacher_interactions.py",
    ]
    for name in ("original_replay", "old_projection_targets"):
        wanted["36304741914"] += [
            f"teachers/{name}/{file}"
            for file in ("teacher.pt", "keys.npz", "metadata.json")
        ]
    wanted["36296604190"] += ["labels/" + sp + ".npz" for sp in SPLITS]
    for _, _, run, arm in archived_specs():
        wanted[run] += [
            f"arms/{arm}/{file}"
            for file in ("model.pt", "fit.npz", "tune.npz", "hold.npz")
        ]
    receipts = []
    for run, names in wanted.items():
        receipts.extend(restore(args.out, run, names))
        verify = c.panel.read_json(
            args.out / "archive" / run / "runner_verification.json"
        )
        assert verify["verified"] and verify["max_absolute_error"] == 0.0
    c.write(args.out / "source_receipts.json", receipts)
    source_report = Path(
        "archive/reports/direct_mil_gap/teacher_closure/teacher-closure-36303982311-1/original_teacher_reconstruction.json"
    )
    reconstruction = c.panel.read_json(source_report)
    assert (
        reconstruction["archived_parameter_max_error"]
        == reconstruction["archived_keys_max_error"]
        == 0.0
    )
    shutil.copyfile(source_report, args.out / "original_teacher_reconstruction.json")
    for split in SPLITS:
        source = args.out / "archive/36296604190/labels" / (split + ".npz")
        dest = args.out / "labels" / (split + ".npz")
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, dest)
    teacher = teacher_parity(args.out)
    replay = []
    for variant, seed, run, arm in archived_specs():
        folder = args.out / "archive" / run / "arms" / arm
        row = reference_row(args.out, run, arm)
        assert c.base.sha(folder / "model.pt") == row["checkpoint_sha256"]
        assert c.base.sha(folder / "hold.npz") == row["hold_prediction_sha256"]
        d = data(args.out, variant)
        error, _ = prediction_parity(load_student(folder, seed, d), d, folder)
        assert error == 0.0
        replay.append(
            {
                "variant": variant,
                "seed": seed,
                "origin_run": run,
                "origin_arm": arm,
                "max_absolute_error": error,
                "TUNE_PD": row["tune_PD"],
                "HOLD_PD": row["step03_hold_PD"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "HOLD_prediction_sha256": row["hold_prediction_sha256"],
            }
        )
        print("FAMILY_ALIGNMENT_ARCHIVED_REPLAY", json.dumps(replay[-1]), flush=True)
    c.write(
        args.out / "baseline_replay.json",
        {
            "verified": True,
            "max_absolute_error": 0.0,
            "teacher": teacher,
            "arms": replay,
        },
    )
    c.write(
        args.out / "protocol.json",
        {
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
            "variants": CHANGES,
            "student_seeds": SEEDS,
            "student_epochs": 16,
            "teacher_epochs": 25,
            "new_training": "Only seeds123461/123462 for align_to_old_family; seven archived arms replayed exactly",
            "teacher_refitting_in_this_run": False,
            "teacher_alignment_only": "Conditioning-only archived spec(1,0,0): old cells, old response projection/normalization, old coefficient/decoder targets retained",
            "source_relationship": "Both Family64 versions use same gene_family, PPI spectral, PPI/Joung source, CORUM blocks and same ridge. Response population and target-SVD64 supervision differ.",
            "frozen": [
                "PPI112",
                "response210 basis",
                "donor coefficients",
                "student coefficient targets",
                "decoder",
                "cluster control predictor",
                "ctrl19",
                "gene-shift ridge alpha10000",
                "T=.2",
                "family_weight=4",
                "all1427donors",
                "student loss and optimizer",
            ],
            "source_deduplication": "Deferred by user: PPI remains inside Family64 and PPI112 in all variants",
            "consistency_scope": "Family64 conditioning alignment only; teacher response cells/frame/objective remain pinned original in all three variants",
            "selection": "Maximum mean TUNE across the same three student seeds, freeze all new predictions before HOLD. No checkpoint sweep.",
            "FIT_used_for_fitting": True,
            "TUNE_used_for_selection_only": True,
            "FIT_plus_TUNE_refit": False,
            "HOLD_response_truth_access_before_freeze": False,
            "already_frozen_archived_HOLD_receipt_exception": True,
            "population_contract": "historical_treated_current_controls_v1",
            "fixed_hashes": {name: expected for name, (_, expected) in FIXED.items()},
            "archive_revisions": {
                run: revision for run, (revision, _) in ARCHIVES.items()
            },
        },
    )


def record_new(args, model, d, seed, history):
    variant = "align_to_old_family"
    name = f"{variant}_s{seed}"
    folder = args.out / "arms" / name
    folder.mkdir(parents=True)
    predictions, diagnostics = c.pop.predict(model.eval(), d)
    for split in SPLITS:
        c.save(
            folder / (split + ".npz"),
            **{
                k: v
                for k, v in predictions[split].items()
                if split != "fit" or not k.startswith("gene_delta")
            },
        )
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "epoch": 16,
            "seed": seed,
        },
        folder / "model.pt",
    )
    tune = c.load(args.out / "labels/tune.npz")
    np.testing.assert_array_equal(tune["perts"], d["perts"]["tune"])
    with torch.no_grad():
        losses = {
            sp: c.pop.numeric_terms(c.a.learning.terms(model, d, sp, {}))
            for sp in ("fit", "tune")
        }
    return {
        "arm": name,
        "variant": variant,
        "seed": seed,
        "student_epoch": 16,
        "teacher_epoch": 25,
        "tune_PD": float(
            c.panel.pearson_delta(predictions["tune"]["gene_delta"], tune["gene_delta"])
        ),
        "coefficient_row_correlation": {
            sp: float(
                c.panel.pearson_rows(
                    predictions[sp]["coefficients"], d["targets"][sp].cpu().numpy()
                ).mean()
            )
            for sp in ("fit", "tune")
        },
        "teacher_alignment_fit": float(
            F.cosine_similarity(
                torch.as_tensor(predictions["fit"]["student_query"], device="cuda"),
                d["keys"],
                dim=1,
            ).mean()
        ),
        "teacher_alignment_tune": None,
        "unavailable_diagnostics": {
            "TUNE_teacher_alignment": "No privileged TUNE teacher embedding; TUNE identity and total loss unavailable"
        },
        "collapse": c.a.frozen.collapse_statistics(model, d),
        "retrieval": diagnostics,
        "loss_terms": losses,
        "history": history,
        "checkpoint_sha256": c.base.sha(folder / "model.pt"),
        "hold_prediction_sha256": c.base.sha(folder / "hold.npz"),
        "input_artifact_hashes": d["hashes"],
        "teacher_checkpoint_sha256": d["hashes"]["teacher_checkpoint"],
        "source_commit": os.environ["GITHUB_SHA"],
        "github_run_id": os.environ["GITHUB_RUN_ID"],
        "changed_components": CHANGES[variant],
        "student_retrained": True,
        "new_training_in_this_run": True,
        "artifact_folder": str(folder.relative_to(args.out)),
        "legality": {
            "FIT_used_for_fitting": True,
            "TUNE_used_for_selection_only": True,
            "FIT_plus_TUNE_refit": False,
            "HOLD_response_truth_access_before_freeze": False,
        },
    }


def train(args):
    b.guard()
    assert c.panel.read_json(args.out / "baseline_replay.json")["verified"]
    rows = []
    for variant, seed, run, arm in archived_specs():
        r = dict(reference_row(args.out, run, arm))
        # Preserve all original diagnostics and original execution provenance.
        r.update(
            variant=variant,
            origin_arm=arm,
            origin_run=run,
            arm=f"{variant}_s{seed}",
            changed_components=CHANGES[variant],
            new_training_in_this_run=False,
            source_viper_revision=ARCHIVES[run][0],
            artifact_folder=f"archive/{run}/arms/{arm}",
            replay_source_commit=os.environ["GITHUB_SHA"],
            replay_github_run_id=os.environ["GITHUB_RUN_ID"],
        )
        rows.append(r)
    d = data(args.out, "align_to_old_family")
    for seed in (123461, 123462):
        previous = c.pop.SEED
        c.pop.SEED = seed
        try:
            model, history = c.pop.train(d, f"align_to_old_family_s{seed}")
        finally:
            c.pop.SEED = previous
        row = record_new(args, model, d, seed, history)
        rows.append(row)
        c.write(args.out / "arms" / row["arm"] / "tune_result.json", row)
        print("FAMILY_ALIGNMENT_TUNE", row["arm"], row["tune_PD"], flush=True)
    means = {
        v: float(np.mean([r["tune_PD"] for r in rows if r["variant"] == v]))
        for v in VARIANTS
    }
    assert all(sum(r["variant"] == v for r in rows) == 3 for v in VARIANTS)
    selected = max(VARIANTS, key=lambda v: means[v])
    c.write(args.out / "tune_records.json", rows)
    c.write(
        args.out / "tune_freeze.json",
        {
            "selected": selected,
            "mean_TUNE": means,
            "all_predictions_frozen": True,
            "new_arm_HOLD_truth_opened": False,
            "selection": "Maximum paired three-seed mean TUNE; no HOLD-based selection",
            "prediction_hashes": {r["arm"]: r["hold_prediction_sha256"] for r in rows},
        },
    )
    print("FAMILY_ALIGNMENT_FREEZE", means, selected, flush=True)


def evaluate(args):
    b.guard()
    frozen = c.panel.read_json(args.out / "tune_freeze.json")
    rows = c.panel.read_json(args.out / "tune_records.json")
    truth = c.load(args.out / "labels/hold.npz")
    for r in rows:
        path = args.out / r["artifact_folder"] / "hold.npz"
        assert c.base.sha(path) == frozen["prediction_hashes"][r["arm"]]
        p = c.load(path)
        np.testing.assert_array_equal(p["perts"], truth["perts"])
        pd = float(c.panel.pearson_delta(p["gene_delta"], truth["gene_delta"]))
        if not r["new_training_in_this_run"]:
            assert abs(pd - r["step03_hold_PD"]) < 1e-12
        r.update(
            step02_hold_PD=pd,
            step03_hold_PD=pd,
            step03_mode="No added calibration",
            query_only_hold_PD=float(
                c.panel.pearson_delta(p["gene_delta_q_only"], truth["gene_delta"])
            ),
            selected_by_TUNE=r["variant"] == frozen["selected"],
        )
    controls = {r["seed"]: r for r in rows if r["variant"] == "mixed_reference"}
    summary = {}
    for variant in VARIANTS:
        rr = [r for r in rows if r["variant"] == variant]
        for r in rr:
            r["delta_hold_vs_paired_reference"] = (
                r["step03_hold_PD"] - controls[r["seed"]]["step03_hold_PD"]
            )
            r["delta_tune_vs_paired_reference"] = (
                r["tune_PD"] - controls[r["seed"]]["tune_PD"]
            )
            print(
                "FAMILY_ALIGNMENT_HOLD",
                r["arm"],
                r["tune_PD"],
                r["step03_hold_PD"],
                r["delta_hold_vs_paired_reference"],
                flush=True,
            )
        summary[variant] = {
            "mean_TUNE": float(np.mean([r["tune_PD"] for r in rr])),
            "mean_HOLD": float(np.mean([r["step03_hold_PD"] for r in rr])),
            "mean_HOLD_delta_vs_reference": float(
                np.mean([r["delta_hold_vs_paired_reference"] for r in rr])
            ),
        }
    assert abs(summary["mixed_reference"]["mean_HOLD"] - MEAN_REFERENCE) < 1e-12
    c.write(args.out / "results.json", rows)
    c.write(
        args.out / "summary.json",
        {
            "variants": summary,
            "selected_by_TUNE": frozen["selected"],
            "new_student_fits": 2,
            "archived_arm_replays": 7,
            "fresh_teacher_fits": 0,
        },
    )
    lines = [
        "| Configuration | Mean TUNE | Mean HOLD | HOLD change |",
        "|---|---:|---:|---:|",
    ]
    for variant, r in summary.items():
        lines.append(
            f"| {variant} | {r['mean_TUNE']:.9f} | {r['mean_HOLD']:.9f} | {r['mean_HOLD_delta_vs_reference']:+.9f} |"
        )
    (args.out / "results.md").write_text("\n".join(lines) + "\n")


def verify(args):
    b.guard()
    rows = c.panel.read_json(args.out / "results.json")
    errors = {}
    for r in rows:
        folder = args.out / r["artifact_folder"]
        assert c.base.sha(folder / "model.pt") == r["checkpoint_sha256"]
        assert c.base.sha(folder / "hold.npz") == r["hold_prediction_sha256"]
        d = data(args.out, r["variant"])
        error, _ = prediction_parity(load_student(folder, r["seed"], d), d, folder)
        errors[r["arm"]] = error
    teacher = teacher_parity(args.out)
    assert max(errors.values()) == 0.0
    c.write(
        args.out / "runner_verification.json",
        {
            "verified": True,
            "max_absolute_error": 0.0,
            "arms": errors,
            "teacher": teacher,
            "source_commit": os.environ["GITHUB_SHA"],
            "github_run_id": os.environ["GITHUB_RUN_ID"],
            "all_nine_arms_replayed": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "evaluate", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
