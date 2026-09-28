"""Persist the verified single-model paired stronger-hint fresh continuation in ViperCloud."""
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
    if not verification.get("kl_reference_verified") or not verification.get("fresh_initialization_verified"):
        raise RuntimeError("KL reference replay failed")
    if not verification.get("orthogonal_initialization_verified") or not verification.get("oracle_targets_verified"):
        raise RuntimeError("Aligned training reference replay failed")
    if not verification.get("oracle_hints_verified") or not verification.get("continuation_state_verified"):
        raise RuntimeError("Hint or continuation replay failed")
    if not verification.get("second_initialization_verified"):
        raise RuntimeError("Second initialization replay failed")
    if verification["canonical_hold_error"] > 2e-6:
        raise RuntimeError("Frozen baseline drift")
    if len(result["rows"]) != 11 or any(row["active_models"] != 1 for row in result["rows"]):
        raise RuntimeError("Incomplete single-model panel")
    # Preserve paths so these sources can be inspected as a coherent tree.
    names = [
        "src/rico/experiments/direct_mil_metric_hint_finish.py", "tools/publish_metric_hint_finish.py",
        ".github/workflows/direct-mil-metric-hint-finish.yml", "reports/direct_mil_metric_hint_finish_protocol_2026-09-27.md",
        "configs/direct_mil_architecture_policy.json", "configs/frozen_direct_mil_fc_spectral_film_single_058_candidate_2026-09-27.json",
        "src/rico/experiments/direct_mil_metric_hint_confirm.py",
        "src/rico/experiments/direct_mil_metric_hint_fresh.py",
        "src/rico/experiments/direct_mil_metric_broad_fresh.py",
        "src/rico/experiments/direct_mil_metric_aligned_fresh.py",
        "src/rico/experiments/direct_mil_metric_fresh.py",
        "src/rico/experiments/direct_mil_metric_kl.py",
        "src/rico/experiments/direct_mil_learned_metric.py",
        "src/rico/experiments/direct_mil_retrieval_residual.py",
        "src/rico/experiments/direct_mil_graph_probe.py", "src/rico/domain/direct_mil.py",
        "src/rico/experiments/direct_mil_spectral_calibration.py", "src/rico/experiments/direct_mil_fc_shift_confirmation.py",
        "src/rico/experiments/direct_mil_fc_graph_cell_ablation.py", "src/rico/experiments/direct_mil_head_identity_ablation.py",
        "src/rico/experiments/direct_mil_cell_input_ablation.py", "src/rico/experiments/direct_mil_1500_clean_recovery.py",
        "src/rico/experiments/direct_mil_unified_encoder_panel.py", "src/rico/experiments/clean_mil_behavior_distill.py",
    ]
    for name in names:
        target = out / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
    prefix = "experiments/direct_mil_metric_hint_finish/" + out.name + "/"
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
