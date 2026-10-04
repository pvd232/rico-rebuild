"""Verify both archive indices and publish the final decision/verification bundle."""

import contextlib
import json
from pathlib import Path

from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import ResolvedFileRef

from rico.domain.shared_program.serialization import file_sha256


def main():
    root = Path.cwd()
    out = root / "archive/reports/family_finalization"
    out.mkdir(parents=True, exist_ok=True)
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    destination = ViperCloudDestination(owner="pvd232", workspace="rico_rebuild")
    indices = {}
    publications = {}
    for host in ("primary", "secondary"):
        folder = root / "archive/reports/family_archive" / host
        publications[host] = json.loads((folder / "publication.json").read_text())
        ref = ResolvedFileRef.model_validate(next(iter(publications[host].values())))
        assert file_sha256(folder / "index.json") == ref.sha256
        cloud.verify_file(ref)
        indices[host] = json.loads((folder / "index.json").read_text())
        assert indices[host]["all_cloud_files_verified"]
    native = json.loads(
        (root / "archive/reports/final_modern_family/verification.json").read_text()
    )
    assert native["verification_driver_sha256"] == file_sha256(
        root / "tools/finalize_modern_family.py"
    )
    assert (
        native["viper"]["status"] == "verified"
        and native["viper"]["independently_verified"]
    )
    assert (
        native["exact_prediction_replay"] == dict(tune=True, hold=True)
        and native["threshold_met"]
    )
    decision = json.loads(
        (root / "archive/reports/family_decision/decision.json").read_text()
    )
    assert decision["hold"] == native["hold"] and decision["tune"] == native["tune"]
    restore = json.loads(
        (
            root / "archive/reports/family_archive/primary/restore_verification.json"
        ).read_text()
    )
    assert restore["cloud_restore_verified"]
    model_name = "rico-gene-supervision/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/modern_family_proxy_removed_20261004_s123464/model.pt"
    model = indices["primary"]["files"][model_name]
    assert model["sha256"] == restore["model_sha256"]
    covered = {k: v for index in indices.values() for k, v in index["files"].items()}
    selected_models = [k for k in covered if k.endswith("/model.pt")]
    # Every newly trained arm must have a preserved selected checkpoint.
    for experiment in decision["experiments"]:
        assert any("/" + experiment + "/model.pt" in k for k in selected_models), (
            experiment
        )
    completion = dict(
        status="complete",
        tune=native["tune"],
        hold=native["hold"],
        historical_HOLD_threshold=decision["historical_threshold"],
        full_Family64_replacement=False,
        modern_annotations_every_Family64_consumer=True,
        CORUM_removed_from_student_and_canonical_proxies=True,
        code_review="FINAL_FAMILY_REVIEW.md",
        native_viper_verified=True,
        exact_prediction_replay=native["exact_prediction_replay"],
        chosen_model_cloud_reference=model,
        cloud_restore_verified=True,
        all_new_selected_checkpoints_preserved=True,
        archives=publications,
        logical_archive_entries=len(covered),
        preserved_selected_checkpoints=len(selected_models),
        interpretation="Single-seed development-HOLD acceptance and exact reproducibility; no independent generalization claim.",
    )
    (out / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
    paths = [
        out / "completion.json",
        root / "archive/reports/family_decision/decision.json",
        root / "archive/reports/final_modern_family/verification.json",
        root / "archive/reports/final_modern_family/cache_eviction.json",
        root / "archive/reports/family_archive/primary/restore_verification.json",
        root / "FAMILY_EXPERIMENT_DECISION.md",
        root / "MODERN_FAMILY_METHODS.md",
        root / "FINAL_FAMILY_REVIEW.md",
        root / "configs/shared_program_modern_baseline.json",
    ]
    paths += list((root / "archive/reports/final_modern_family").glob("terminal*"))
    paths += list(
        (root / "archive/reports/final_modern_family").glob(
            "postverification_cache_eviction.json"
        )
    )
    with (
        (out / "upload.log").open("a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        refs = cloud.resolved_files(
            destination, {str(p.relative_to(root)): p for p in paths}
        )
        for ref in refs.values():
            cloud.verify_file(ref)
        (out / "publication.json").write_text(
            json.dumps(
                {k: v.model_dump(mode="json") for k, v in refs.items()}, indent=2
            )
            + "\n"
        )
    print(
        "FINAL_COMPLETE",
        json.dumps(
            {
                k: v
                for k, v in completion.items()
                if k not in ("archives", "chosen_model_cloud_reference")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
