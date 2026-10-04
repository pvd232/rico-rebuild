"""Native Viper train/evaluate/benchmark, followed by exact sprint replay checks."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from rico.commands.publish_shared_program_benchmark import execute
from rico.commands.run_architecture_suite import paired, pearson_rows
from rico.domain.shared_program.architecture import Architecture
from rico.domain.shared_program.serialization import file_sha256
from rico.stages.shared_program import SharedProgramTrainConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument(
        "--candidate",
        type=Path,
        help="Retry confirmation of an existing successful native candidate",
    )
    a = p.parse_args()
    root = Path.cwd()
    out = root / "archive/reports/final_modern_family"
    out.mkdir(parents=True, exist_ok=True)
    reference = json.loads((a.reference / "result.json").read_text())
    recipe = reference["config"]
    allowed = SharedProgramTrainConfig.model_fields
    config = {k: v for k, v in recipe.items() if k in allowed}
    config.update({k: v for k, v in recipe["architecture"].items() if k in allowed})
    config = SharedProgramTrainConfig(**config)
    arch = Architecture(
        **{k: getattr(config, k) for k in recipe["architecture"] if k in allowed}
    )
    assert arch == Architecture(**recipe["architecture"]), (
        "Native adapter changes the accepted architecture"
    )
    (out / "config.json").write_text(config.model_dump_json(indent=2) + "\n")
    name = "modern_family_no_hash_corum_proxy_removed_final_20261004"
    if a.candidate:
        from viper import execution

        if shutil.disk_usage(root).free < 5 * 1024**3:
            raise RuntimeError(
                "Free verified transient copies before confirmation; need at least 5 GiB"
            )
        confirmation = execution.benchmark(
            root, a.candidate, root / "benchmarks" / f"{name}.spec.yaml"
        )
        result = dict(
            candidate=str(
                a.candidate.relative_to(root)
                if a.candidate.is_absolute()
                else a.candidate
            ),
            confirmation=str(confirmation.path.relative_to(root)),
            status=confirmation.status,
            independently_verified=confirmation.status == "verified",
            seed=config.seed,
            confirmation_retried_after_verified_cache_eviction=True,
        )
        assert result["independently_verified"], "Viper confirmation did not verify"
    else:
        result = execute(
            root,
            "inputs/modern_family_proxy_removed",
            name,
            confirm=True,
            train_config=config,
        )
    run = (root / result["candidate"]).parent
    train = run / "archive/exports/train_shared_program"
    predictions = {
        "tune": train / "selection_predictions/training/tune_predictions.npz",
        "hold": run
        / "archive/exports/evaluate_response/predictions/evaluation/predictions.npz",
    }
    report = dict(
        viper=result,
        source_result_sha256=file_sha256(a.reference / "result.json"),
        verification_driver_sha256=file_sha256(Path(__file__)),
        comparisons={},
        exact_prediction_replay={},
    )
    for split, path in predictions.items():
        reference_path = a.reference / (split + "_predictions.npz")
        with np.load(reference_path) as expected, np.load(path) as actual:
            for key in ("prediction", "target", "perts", "genes"):
                np.testing.assert_array_equal(expected[key], actual[key])
            report[split] = float(
                pearson_rows(actual["prediction"], actual["target"]).mean()
            )
        report["exact_prediction_replay"][split] = True
        report["comparisons"][split] = paired(
            root / "archive/references/baseline" / (split + "_predictions.npz"), path
        )
    report.update(
        HOLD_threshold=0.6210926288210394,
        threshold_met=report["hold"] >= 0.6210926288210394,
        full_Family64_replacement=False,
        modern_annotations_every_Family64_consumer=True,
        CORUM_removed_from_student_and_proxy_descriptor=True,
        interpretation="Same-seed reproducibility and development-HOLD parity; not independent generalization evidence.",
    )
    assert report["threshold_met"]
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "FINAL_VERIFIED",
        json.dumps({k: v for k, v in report.items() if k not in ("comparisons",)}),
        flush=True,
    )


if __name__ == "__main__":
    main()
