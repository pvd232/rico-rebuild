"""Persist the verified single-model fresh response-supervised teacher/student experiment in ViperCloud."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from viper._cloud import ViperCloudDestination, manifest_revision
from viper.gcs import GcsProvider
from viper.references import SnapshotFileRef


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    verification = json.loads((out / "runner_verification.json").read_text())
    result = json.loads((out / "results.json").read_text())
    if not verification["verified"] or not verification["fresh_process"] or verification["max_error"] > 1e-6:
        raise RuntimeError("Fresh replay failed")
    if not verification.get("fresh_initialization_verified") or not verification.get("no_old_predictor_supervision"):
        raise RuntimeError("Fresh response training contract failed")
    if not verification.get("loss_logs_verified") or not verification.get("teacher_frozen_verified"):
        raise RuntimeError("Seed control or teacher freeze verification failed")
    anchor = json.loads((out / "anchor_verification.json").read_text())
    if not anchor["verified"] or anchor["max_score_error"] > 1e-7 or anchor["max_reference_loss_error"] > 1e-6:
        raise RuntimeError("Historical diagonal reproduction failed")
    if len(result["rows"]) != 80 or any(row["active_models"] != 1 for row in result["rows"]):
        raise RuntimeError("Incomplete single-model panel")
    # Preserve paths so these sources can be inspected as a coherent tree.
    names = [
        "src/rico/experiments/direct_mil_student_auxiliary.py", "tools/publish_student_auxiliary.py",
        "src/rico/experiments/direct_mil_student_auxiliary_finalize.py", "tools/publish_student_auxiliary_finalized.py",
        ".github/workflows/direct-mil-student-auxiliary-finalize.yml", "reports/direct_mil_student_auxiliary_finalization_2026-09-28.md",
        ".github/workflows/direct-mil-student-auxiliary.yml", "reports/direct_mil_student_auxiliary_protocol_2026-09-28.md",
        "configs/direct_mil_architecture_policy.json", "configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json",
        "src/rico/experiments/direct_mil_fresh_response.py", "src/rico/experiments/direct_mil_fresh_narrow.py", "src/rico/experiments/direct_mil_anchor_fade.py", "src/rico/experiments/direct_mil_seed_cross.py", "src/rico/experiments/direct_mil_teacher_architecture.py",
        "src/rico/experiments/direct_mil_head_identity_ablation.py", "src/rico/experiments/clean_mil_frozen_teacher.py", "src/rico/experiments/direct_mil_graph_probe.py",
        "src/rico/domain/direct_mil.py", "src/rico/experiments/direct_mil_1500_clean_recovery.py",
        "src/rico/experiments/clean_mil_ablation.py", "src/rico/experiments/clean_mil_behavior_distill.py",
    ]
    for name in names:
        target = out / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
    prefix = "experiments/direct_mil_student_auxiliary/" + out.name + "/"
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "cloud_results.ref.json")
    items = tuple(SnapshotFileRef(path=prefix + p.relative_to(out).as_posix(), sha256=sha(p), bytes=p.stat().st_size) for p in files)
    provider = GcsProvider(out, "mantra-mlfg-prod-uscentral1-8e7a")
    snapshot = provider.publish_revision(destination=ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        revision=manifest_revision(items), sources={i.path: p for i, p in zip(items, files, strict=True)}, files=items)
    for item in items:
        provider.verify_file(provider.file_ref(snapshot, item.path), item)
    receipt = {"snapshot": snapshot.model_dump(mode="json"), "prefix": prefix, "files": len(items),
               "bytes": sum(i.bytes for i in items), "all_cloud_files_verified": True}
    (out / "cloud_results.ref.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
