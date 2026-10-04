"""Fresh Family64 replacement study after the architecture factorial is frozen."""

import argparse
import json
import time
import traceback
from pathlib import Path

from rico.commands.run_architecture_suite import Suite, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--architecture-report", type=Path, required=True)
    p.add_argument("--name", default="rico_family_study_20261003")
    a = p.parse_args()
    architecture_report = a.architecture_report
    status = json.loads((architecture_report / "postflight_status.json").read_text())
    if status["status"] != "architecture_verified":
        raise RuntimeError("Architecture confirmations must finish first")
    frozen = json.loads((architecture_report / "frozen_architecture.json").read_text())
    suite = Suite(a.root, a.name)
    gate = json.loads(
        (
            a.root
            / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup/biological_cuda_20261003.json"
        ).read_text()
    )
    if not gate["passed"] or gate["source"] != suite.source:
        raise RuntimeError("CUDA gate does not cover this source")
    if gate["architecture"] != frozen["architecture"]:
        raise RuntimeError("CUDA gate does not cover the selected architecture")
    write(suite.report / "architecture_source.json", frozen)
    arch = frozen["architecture"]
    try:
        baseline = suite.arm(
            "F64_prepared", dict(arch, identity_encoder="prepared_family64"), 123464
        )
        real = suite.arm(
            "F64_biological",
            dict(arch, identity_encoder="biological"),
            123464,
            reference=baseline,
        )
        shuffled = suite.arm(
            "F64_shuffled",
            dict(arch, identity_encoder="biological_shuffled"),
            123464,
            reference=baseline,
        )
        effect = suite.comparison(baseline, real)
        specificity = suite.comparison(shuffled, real)
        write(
            suite.report / "family_decision.json",
            dict(
                replacement_effect=effect,
                biological_specificity=specificity,
                selection_split="tune",
                hold_used_for_selection=False,
                supported=effect["positive"],
                selected="F64_biological" if effect["positive"] else "F64_prepared",
                full_end_to_end=False,
                remaining=[
                    "fixed response basis and cell projection",
                    "Interaction112",
                    "GenePT and graph assets",
                    "frozen FIT cluster decoder and modular control fit",
                ],
            ),
        )
        write(
            suite.report / "status.json",
            dict(
                status="family_candidates_complete",
                finished_at=time.time(),
                independent_confirmation="pending",
            ),
        )
        suite.publish()
    except BaseException:
        write(
            suite.report / "failure.json",
            dict(time=time.time(), traceback=traceback.format_exc()),
        )
        write(suite.report / "status.json", dict(status="failed", time=time.time()))
        suite.publish()
        raise


if __name__ == "__main__":
    main()
