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
from run_progress import concise_console
from viper.references import ResolvedRunRef
from viper.retention import evict_cloud_backed_run_files
from viper.serialization import parse_yaml_bytes

from rico.commands.run_architecture_suite import Suite, paired, write


def main():
    root = Path.cwd()
    name = "gene_family_student_isolation_20261004_s123464"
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
        print("PROGRESS", phase, kwargs, flush=True)

    if (out / "result.json").exists():
        raise RuntimeError("Completed receipt exists; do not duplicate fit")
    try:
        gate = json.loads((out / "cuda_gate.json").read_text())
        assert gate["passed"]
        assert gate["source"] == suite.source
        parent = out.parent / "corum_student_isolation_20261004"
        label = "student_minus_corum"
        reference = json.loads((parent / "result.json").read_text())
        original = json.loads((parent / "preparation.json").read_text())
        current = json.loads(
            (root / "inputs/gene_family_student_removed/manifest.json").read_text()
        )
        assert (
            original
            == json.loads(
                (root / "inputs/corum_student_removed/manifest.json").read_text()
            )["student_family_intervention"]
        )
        from rico.domain.shared_program.serialization import file_sha256

        for key in ("response_data", "dependency", "cell_pool", "tune_truth"):
            path = (
                root
                / "inputs/gene_family_student_removed"
                / (key + (".npz" if key == "tune_truth" else ".pt"))
            )
            assert file_sha256(path) == current["files"][key]["sha256"], key
        baseline_training = json.loads((parent / "training.json").read_text())
        write(out / "reference.json", reference)
        assert (
            current["gene_family_student_intervention"]["baseline_dependency_sha256"]
            == json.loads(
                (root / "inputs/corum_student_removed/manifest.json").read_text()
            )["files"]["dependency"]["sha256"]
        )
        config = dict(
            reference["config"],
            reference_curve=[
                r["metrics"]["pearson_delta"] for r in baseline_training["history"]
            ],
        )
        assert (
            config["seed"] == 123464
            and config["minimum_passes"] == 0
            and config["plateau_patience"] == 3
        )
        write(out / "config.json", config)
        experiment = name + "_minus_gene_family"
        status("training", arm="student_minus_corum_minus_gene_family")
        command = [
            sys.executable,
            "-m",
            "rico.commands.publish_shared_program_benchmark",
            "--root",
            str(root),
            "--input-dir",
            "inputs/gene_family_student_removed",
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
        baseline_tune = parent / "tune_predictions.npz"
        baseline_hold = parent / "hold_predictions.npz"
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
            "# Gene-family direct-student removal on promoted baseline\n\n"
            f"TUNE PD: {result['tune']:.9f}; diagnostic HOLD PD: {hold_pd:.9f}. "
            f"Selected pass {result['selected_epoch']} of {result['completed_passes']}; {result['termination']}.\n\n"
            f"Matched TUNE change: {comparisons['tune']['delta']:+.9f}; HOLD change: {comparisons['hold']['delta']:+.9f}.\n\n"
            f"Reference: {label}, seed {config['seed']}; prepared input hashes and common teacher trajectory match exactly. "
            "Frozen gene-family contribution removed from direct student input; CORUM removal retained. Teacher, graph proxies, process branch, control, and noise match the promoted baseline. Conditional single-seed evidence.\n"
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
                "Report gene-family student removal versus promoted CORUM baseline",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "push", "origin", "HEAD:feat/clean-architecture-suite-20261003"],
            check=True,
        )
        status("complete", tune=result["tune"], hold=hold_pd)
        suite.publish()
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "tune",
                        "hold",
                        "selected_epoch",
                        "completed_passes",
                        "termination",
                    )
                }
            ),
            flush=True,
        )
    except BaseException:
        status("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    with concise_console(
        Path.cwd()
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
        / "gene_family_student_isolation_20261004_s123464"
        / "raw_console.log"
    ):
        main()
