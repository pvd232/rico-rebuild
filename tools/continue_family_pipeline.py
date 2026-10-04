"""Continue the complete Family64 study after the pinned architecture finishes.

This serialized worker holds a lock and records every transition. Failures stop
the sequence with a traceback; they never become successful completion claims.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--architecture-root", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    name = "rico_family_study_20261003"
    report = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
        / name
    )
    report.mkdir(parents=True, exist_ok=True)
    lock = (report / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    architecture = (
        a.architecture_root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/rico_clean_suite_20261003"
    )

    def write(status, **kwargs):
        out = report / "pipeline_status.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(status=status, pid=os.getpid(), time=time.time(), **kwargs),
                indent=2,
            )
            + "\n"
        )
        os.replace(tmp, out)

    def command(args, label):
        write(label, command=args)
        with (report / (label + ".log")).open("a") as log:
            child = subprocess.Popen(
                args, cwd=root, stdout=log, stderr=subprocess.STDOUT
            )
            write(label, command=args, child_pid=child.pid)
            code = child.wait()
        if code:
            raise RuntimeError(label + " failed, exit " + str(code))
        return child.pid

    try:
        write("waiting_for_architecture_verification")
        deadline = time.monotonic() + 24 * 3600
        while True:
            path = architecture / "postflight_status.json"
            if path.exists():
                status = json.loads(path.read_text())["status"]
                if status == "architecture_verified":
                    break
                if status == "waiting_for_controller_repair":
                    raise RuntimeError("Architecture controller needs repair")
            if (architecture / "postflight_failure.json").exists():
                raise RuntimeError(
                    "Architecture confirmation failed; repair before continuing"
                )
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Architecture verification did not finish within 24 hours"
                )
            time.sleep(30)
        # Confirmation status is written before report publication/commit. Wait
        # for its process to release the GPU; its training must not overlap ours.
        while subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip():
            time.sleep(10)
        command(
            [
                sys.executable,
                "tools/check_biological_architecture_cuda.py",
                "--architecture-json",
                str(architecture / "frozen_architecture.json"),
            ],
            "cuda_gate",
        )
        pid = command(
            [
                sys.executable,
                "-m",
                "rico.commands.run_family_study",
                "--root",
                str(root),
                "--architecture-report",
                str(architecture),
            ],
            "family_training",
        )
        command(
            [
                sys.executable,
                "tools/complete_clean_suite.py",
                "--root",
                str(root),
                "--controller-pid",
                str(pid),
                "--name",
                name,
                "--study",
                "family",
            ],
            "family_confirmation",
        )
        # The completed source and measured evidence join the user's clean PR.
        command(
            ["git", "fetch", "origin", "feat/clean-architecture-suite-20261003"],
            "fetch_clean_pr",
        )
        command(
            [
                "git",
                "merge",
                "--no-edit",
                "origin/feat/clean-architecture-suite-20261003",
            ],
            "merge_clean_pr",
        )
        command(
            ["git", "push", "origin", "HEAD:feat/clean-architecture-suite-20261003"],
            "publish_clean_pr",
        )
        write("family_verified_and_published", full_end_to_end=False)
        owners = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not owners:
            subprocess.run(["sudo", "-n", "shutdown", "-h", "+2"], check=True)
    except BaseException:
        write("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
