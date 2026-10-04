"""One fresh conditional source-removal fit with immutable matched reference."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from viper.references import ResolvedRunRef
from viper.retention import evict_cloud_backed_run_files
from viper.serialization import parse_yaml_bytes

from rico.commands.run_architecture_suite import Suite, paired, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(123464, 123461), default=123464)
    args = parser.parse_args()
    root = Path.cwd()
    base_name = "corum_student_isolation_20261004"
    name = base_name if args.seed == 123464 else base_name + "_s" + str(args.seed)
    suite = Suite(root, name)
    out = suite.report
    lock = (out / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()

    def status(phase, **kwargs):
        write(
            out / "status.json",
            dict(
                status=phase,
                pid=os.getpid(),
                time=time.time(),
                source=suite.source,
                **kwargs,
            ),
        )

    if (out / "result.json").exists():
        raise RuntimeError("Completed receipt exists; do not duplicate fit")
    try:
        if args.seed != 123464:
            for filename in ("cuda_gate.json", "preparation.json"):
                (out / filename).write_bytes(
                    (out.parent / base_name / filename).read_bytes()
                )
        gate = json.loads((out / "cuda_gate.json").read_text())
        assert gate["passed"]
        baseline_root = Path(
            "/home/machina/rico-family-study"
            if args.seed == 123464
            else "/home/machina/rico-clean-suite"
        )
        study = (
            "rico_family_study_20261003"
            if args.seed == 123464
            else "rico_clean_suite_20261003"
        )
        label = "F64_prepared" if args.seed == 123464 else "S7_combined_s123461"
        parent = (
            baseline_root
            / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
            / study
        )
        reference = next(
            r
            for r in json.loads((parent / "all_arms.json").read_text())
            if r["label"] == label
        )
        original = json.loads(
            (baseline_root / "inputs/shared_program_external/manifest.json").read_text()
        )
        current = json.loads(
            (root / "inputs/shared_program_external/manifest.json").read_text()
        )
        for key in ("response_data", "dependency", "cell_pool", "tune_truth"):
            assert (
                original["files"][key]["sha256"] == current["files"][key]["sha256"]
            ), key
        write(out / "reference.json", reference)
        config = dict(reference["config"], reference_curve=reference["curve"])
        assert (
            config["seed"] == args.seed
            and config["minimum_passes"] == 0
            and config["plateau_patience"] == 3
        )
        write(out / "config.json", config)
        experiment = name + "_student_minus_corum"
        status("training", arm="student_minus_corum")
        command = [
            sys.executable,
            "-m",
            "rico.commands.publish_shared_program_benchmark",
            "--root",
            str(root),
            "--input-dir",
            "inputs/corum_student_removed",
            "--experiment-id",
            experiment,
            "--config",
            str(out / "config.json"),
            "--candidate-only",
        ]
        with (out / "run.log").open("w") as log:
            child = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if child.wait():
                raise RuntimeError(f"VIPER candidate failed: exit {child.returncode}")
        info = json.loads((root / (experiment + "_result.json")).read_text())
        run = (root / info["candidate"]).parent
        train = run / "archive/exports/train_shared_program"
        record = json.loads(
            (train / "training_record/training/training.json").read_text()
        )
        write(out / "training.json", record)
        tune = train / "selection_predictions/training/tune_predictions.npz"
        hold = (
            run
            / "archive/exports/evaluate_response/predictions/evaluation/predictions.npz"
        )
        for split, path in [("tune", tune), ("hold", hold)]:
            (out / (split + "_predictions.npz")).write_bytes(path.read_bytes())
        baseline_tune = baseline_root / reference["predictions"]
        baseline_hold = baseline_root / reference["predictions"]
        baseline_hold = baseline_hold.with_name("hold_predictions.npz")
        baseline_training = json.loads(
            baseline_tune.with_name("training.json").read_text()
        )
        n = min(
            len(record["teacher_history"]), len(baseline_training["teacher_history"])
        )
        teacher_equal = (
            record["teacher_initial_sha256"]
            == baseline_training["teacher_initial_sha256"]
            and record["teacher_history"][:n]
            == baseline_training["teacher_history"][:n]
        )
        if not teacher_equal:
            raise RuntimeError("Teacher trajectory differs from the matched baseline")
        comparisons = {
            split: paired(base, out / (split + "_predictions.npz"))
            for split, base in [("tune", baseline_tune), ("hold", baseline_hold)]
        }
        with np.load(hold) as z:
            from rico.commands.run_architecture_suite import pearson_rows

            hold_pd = float(pearson_rows(z["prediction"], z["target"]).mean())
        terminal = parse_yaml_bytes((run / "resolved.ref.yaml").read_bytes())
        result = dict(
            **info,
            source=suite.source,
            reference_source=reference["source"],
            config=config,
            tune=record["selection"]["value"],
            hold=hold_pd,
            selected_epoch=record["selected_epoch"],
            completed_passes=record["completed_passes"],
            termination=record["termination"],
            comparisons=comparisons,
            HOLD_used_for_selection=False,
            terminal_ref=terminal,
            reference_reused=True,
            independent_confirmation=False,
            teacher_trajectory_identical=True,
            teacher_common_epochs=n,
        )
        write(out / "result.json", result)
        (out / "RESULTS.md").write_text(
            "# CORUM direct-student removal\n\n"
            f"TUNE PD: {result['tune']:.9f}; diagnostic HOLD PD: {hold_pd:.9f}. "
            f"Selected pass {result['selected_epoch']} of {result['completed_passes']}; {result['termination']}.\n\n"
            f"Matched TUNE change: {comparisons['tune']['delta']:+.9f}; HOLD change: {comparisons['hold']['delta']:+.9f}.\n\n"
            f"Reference: {label}, seed {args.seed}; prepared input hashes and common teacher trajectory match exactly. "
            "Student-only source removal; teacher, graph proxies, existing CORUM process memberships, and control retained. Conditional single-seed evidence. No graph-transfer claim.\n"
        )
        status("preserving_artifacts")
        suite.publish()
        evicted = evict_cloud_backed_run_files(
            root, ResolvedRunRef.model_validate(terminal)
        )
        write(out / "eviction.json", evicted.model_dump(mode="json"))
        status("publishing_report", tune=result["tune"], hold=hold_pd)
        suite.publish()
        files = {
            str(p.relative_to(root)): p
            for p in out.iterdir()
            if p.suffix in (".pt", ".md")
        }
        refs = suite.cloud.resolved_files(suite.destination, files)
        for ref in refs.values():
            suite.cloud.verify_file(ref)
        write(
            out / "additional_cloud_refs.json",
            {k: v.model_dump(mode="json") for k, v in refs.items()},
        )
        subprocess.run(
            [
                "git",
                "add",
                str(out / "RESULTS.md"),
                str(out / "result.json"),
                str(out / "reference.json"),
                str(out / "preparation.json"),
                str(out / "cuda_gate.json"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "commit",
                "-m",
                "Report isolated CORUM student removal and diagnostic HOLD",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "push", "origin", "HEAD:feat/clean-architecture-suite-20261003"],
            check=True,
        )
        status("complete", tune=result["tune"], hold=hold_pd)
        suite.publish()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException:
        status("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
