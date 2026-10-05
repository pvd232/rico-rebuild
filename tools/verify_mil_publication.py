"""Verify a publication refactor with native Viper training and exact array replay."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from viper import execution
from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import ResolvedFileRef

from rico.commands.publish_mil_benchmark import execute
from rico.domain.mil.serialization import file_sha256
from rico.metrics.pearson import pearson_delta_torch
from rico.stages.mil import MILTrainConfig


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def evict_completed_input_copies(
    root: Path,
    run_id: str,
    manifest: dict[str, Any],
    index: dict[str, Any],
    cloud: ViperCloud,
) -> dict[str, Any]:
    """Only completed-run workspace inputs, with independently verified cloud bytes."""
    assert index["all_cloud_files_verified"]
    allowed = {
        manifest["files"][name]["sha256"]
        for name in ("response_data", "dependency", "cell_pool")
    }
    references = {
        v["sha256"]: ResolvedFileRef.model_validate(v)
        for v in index["files"].values()
        if v["sha256"] in allowed
    }
    assert allowed <= references.keys(), "Missing archived input reference"
    for ref in references.values():
        cloud.verify_file(ref)
    removed = []
    for path in sorted((root / ".viper/workspaces" / run_id).rglob("*")):
        if not path.is_file() or path.stat().st_size < 1_000_000:
            continue
        digest = file_sha256(path)
        if digest in allowed:
            removed.append(
                dict(
                    path=str(path.relative_to(root)),
                    sha256=digest,
                    bytes=path.stat().st_size,
                )
            )
            path.unlink()
    return dict(
        run_id=run_id,
        completed_candidate=True,
        verified_cloud_input_refs={
            k: v.model_dump(mode="json") for k, v in references.items()
        },
        removed=removed,
        filesystem_free_bytes=shutil.disk_usage(root).free,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument(
        "--index",
        type=Path,
        default=Path("archive/reports/family_archive/primary/index.json"),
    )
    p.add_argument(
        "--candidate", type=Path, help="Resume confirmation of a completed candidate"
    )
    p.add_argument("--sources", type=Path, default=Path("configs/inputs/mil.json"))
    p.add_argument("--model-inputs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--experiment-id", default="modern_family_publication_cleanup_20261004"
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("archive/reports/publication_gpu")
    )
    p.add_argument("--minimum-free-gib", type=float, default=5.0)
    a = p.parse_args()
    root = Path.cwd().resolve()
    out = root / a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    name = a.experiment_id
    config = MILTrainConfig(
        **json.loads((root / "configs/shared_program_modern_baseline.json").read_text())
    )
    if a.candidate:
        candidate = a.candidate
    else:
        assert shutil.disk_usage(root).free >= a.minimum_free_gib * 1024**3, (
            "Insufficient free space before native candidate"
        )
        result = execute(
            root,
            a.sources,
            name,
            confirm=False,
            train_config=config,
            model_inputs=a.model_inputs,
        )
        candidate = Path(str(result["candidate"]))
        write(out / "candidate.json", result)
    run = (root / candidate).parent
    report: dict[str, Any] = dict(
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        driver_sha256=file_sha256(Path(__file__)),
        candidate=str(candidate),
        reference_result_sha256=file_sha256(a.reference / "result.json"),
        splits={},
    )
    paths = {
        "tune": run
        / "artifacts/train_shared_program/selection_predictions/training/tune_predictions.npz",
        "hold": run
        / "artifacts/evaluate_response/predictions/evaluation/predictions.npz",
    }
    for split, path in paths.items():
        with (
            np.load(
                a.reference / (split + "_predictions.npz"), allow_pickle=False
            ) as expected,
            np.load(path, allow_pickle=False) as actual,
        ):
            for key in ("prediction", "target", "perts", "genes"):
                np.testing.assert_array_equal(expected[key], actual[key])
            score = pearson_delta_torch(
                actual["prediction"], actual["target"], device="cpu"
            )
        report["splits"][split] = dict(
            pearson_delta=score,
            exact_prediction_target_identity_replay=True,
            predictions_sha256=file_sha256(path),
        )
        print("PUBLICATION_SCORE", split, score, "exact_replay=True", flush=True)
    write(out / "candidate_replay.json", report)
    # execute(confirm=False) has returned successfully: no stage is using these
    # disposable input copies. Canonical inputs, models, and unmatched files stay.
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    manifest = json.loads((root / a.manifest).read_text())
    eviction = evict_completed_input_copies(
        root, run.name, manifest, json.loads(a.index.read_text()), cloud
    )
    write(out / "candidate_input_cache_eviction.json", eviction)
    assert shutil.disk_usage(root).free >= a.minimum_free_gib * 1024**3, (
        "Insufficient free space before independent confirmation"
    )
    confirmation = execution.benchmark(
        root, candidate, root / "benchmarks" / f"{name}.spec.yaml"
    )
    report.update(
        status=confirmation.status,
        independently_verified=confirmation.status == "verified",
        confirmation=str(confirmation.path.relative_to(root)),
    )
    write(out / "verification.json", report)
    assert report["independently_verified"], "Native Viper confirmation failed"
    for name_, path in [
        ("candidate", root / candidate),
        ("benchmark", confirmation.path),
    ]:
        shutil.copyfile(path, out / (name_ + ".yaml"))
    refs = cloud.resolved_files(
        ViperCloudDestination(owner="pvd232", workspace="rico_rebuild"),
        {
            str(path.relative_to(root)): path
            for path in sorted(out.iterdir())
            if path.is_file()
        },
    )
    for ref in refs.values():
        cloud.verify_file(ref)
    write(
        out / "publication.json",
        dict(
            all_cloud_files_verified=True,
            files={k: v.model_dump(mode="json") for k, v in refs.items()},
        ),
    )
    print("PUBLICATION_VERIFIED", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
