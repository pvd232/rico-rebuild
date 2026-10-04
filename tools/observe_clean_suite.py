"""Read-only Actions visibility for the already-running L4 experiment.

No training imports, checkpoint reads, process signals, source updates or GPU
allocations. Cancelling this observer does not cancel the research jobs.
"""

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

REL = Path("archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup")
PHASES = (
    "step2",
    "step3",
    "step4",
    "step5",
    "step6",
    "step7",
    "factorial",
    "architecture_verification",
    "family",
    "family_verification",
)


def read(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default
    except json.JSONDecodeError:
        return default  # a writer may be replacing a receipt


def collect(architecture_root, family_root):
    a = architecture_root / REL / "rico_clean_suite_20261003"
    f = family_root / REL / "rico_family_study_20261003"

    def results(folder):
        return [
            {
                k: r.get(k)
                for k in (
                    "label",
                    "tune",
                    "completed_passes",
                    "selected_epoch",
                    "termination",
                    "source",
                )
            }
            for r in read(folder / "all_arms.json", [])
        ]

    decisions = []
    for row in read(a / "decisions.json", []):
        record = {
            k: row.get(k)
            for k in ("reference", "candidate", "delta", "ci95", "positive")
        }
        if "second_seed" in row:
            record["second_seed"] = {
                k: row["second_seed"][k] for k in ("delta", "ci95", "positive")
            }
        decisions.append(record)
    return dict(
        time_utc=datetime.now(timezone.utc).isoformat(),
        architecture=read(a / "status.json", {}),
        architecture_postflight=read(a / "postflight_status.json", {}),
        family=read(f / "status.json", {}),
        family_pipeline=read(f / "pipeline_status.json", {}),
        family_postflight=read(f / "postflight_status.json", {}),
        arms=results(a),
        family_arms=results(f),
        decisions=decisions,
        frozen_architecture=read(a / "frozen_architecture.json", {}),
        confirmations=read(a / "confirmations.json", {}),
        family_confirmations=read(f / "confirmations.json", {}),
        family_decision=read(f / "family_decision.json", {}),
        failures={
            str(p): read(p, {})
            for p in [
                a / "failure.json",
                a / "postflight_failure.json",
                f / "failure.json",
                f / "postflight_failure.json",
            ]
            if p.exists()
        },
    )


def complete(phase, state):
    candidates = [d["candidate"] for d in state["decisions"]]
    if phase == "step2":
        return all(x in candidates for x in ("S2_eight", "S2_full32"))
    if phase == "step3":
        return all(x in candidates for x in ("S3_affine", "S3_context_off"))
    if phase == "step4":
        return sum(str(x).startswith("S4_") for x in candidates) >= 4
    if phase == "step5":
        return "S5_evidence_fallback" in candidates
    if phase == "step6":
        return "S6_propagation12" in candidates
    if phase == "step7":
        return bool(state["frozen_architecture"])
    if phase == "factorial":
        return state["architecture"].get("status") == "architecture_factorial_complete"
    if phase == "architecture_verification":
        return state["architecture_postflight"].get("status") == "architecture_verified"
    if phase == "family":
        return state["family"].get("status") == "family_candidates_complete"
    if phase == "family_verification":
        return state["family_pipeline"].get("status") == "family_verified_and_published"
    raise ValueError(phase)


def failure(state):
    for key in ("architecture", "family", "family_pipeline"):
        if state[key].get("status") == "failed":
            return key + " failed: " + json.dumps(state[key])
    if (
        state["architecture_postflight"].get("status")
        == "waiting_for_controller_repair"
    ):
        return "Architecture controller needs repair"
    # Do not call the overall run successful when its confirmation worker failed.
    for path, record in state["failures"].items():
        if "postflight_failure" in path:
            current = (
                state["family_postflight"]
                if "rico_family_study_" in path
                else state["architecture_postflight"]
            )
            if current.get("status") not in (
                "architecture_verified",
                "family_verified",
            ):
                return path + ": " + json.dumps(record)
    for key in ("architecture", "family_pipeline"):
        record = state[key]
        pid = record.get("pid")
        if pid and record.get("status") not in (
            "architecture_factorial_complete",
            "family_verified_and_published",
        ):
            if not Path("/proc", str(pid)).exists():
                return key + " worker disappeared: " + str(pid)
    return None


def markdown(phase, state):
    lines = [
        "## " + phase.replace("_", " ").title(),
        "",
        "Read-only observation of existing jobs on `mantra-rico-l4-regular-2`. Training is managed by the resident controller; this workflow does not launch or restart it.",
        "",
        "Snapshot: " + state["time_utc"],
        "",
        "| Arm | TUNE PD | Passes | Selected pass | Termination |",
        "|---|---:|---:|---:|---|",
    ]
    for r in state["arms"] + state["family_arms"]:
        lines.append(
            f"| {r['label']} | {r['tune']:.9f} | {r['completed_passes']} | {r['selected_epoch']} | {r['termination']} |"
        )
    lines += [
        "",
        "Current architecture status: `"
        + json.dumps(state["architecture"], sort_keys=True)
        + "`.",
        "",
        "Family pipeline status: `"
        + state["family_pipeline"].get("status", "not started")
        + "`.",
        "",
        "HOLD is not used for architecture selection. Budget exhaustion is not convergence. Source hashes and paired decision evidence are in the JSON artifact.",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--architecture-root", type=Path, default=Path("/home/machina/rico-clean-suite")
    )
    p.add_argument(
        "--family-root", type=Path, default=Path("/home/machina/rico-family-study")
    )
    p.add_argument("--output", type=Path, default=Path("observer-output"))
    p.add_argument("--phase", choices=PHASES, default="step2")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Prevent an accidental output path inside either pinned research checkout.
    for root in (args.architecture_root, args.family_root):
        if args.output.resolve().is_relative_to(root.resolve()):
            raise ValueError("Observer outputs must be outside training checkouts")
    last = None
    while True:
        state = collect(args.architecture_root, args.family_root)
        (args.output / "latest.json").write_text(json.dumps(state, indent=2) + "\n")
        changed = json.dumps(
            {
                k: state[k]
                for k in (
                    "arms",
                    "family_arms",
                    "decisions",
                    "confirmations",
                    "family_confirmations",
                )
            },
            sort_keys=True,
        )
        if changed != last:
            print(markdown(args.phase, state), flush=True)
            last = changed
        try:
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            gpu = "unavailable"
        current = state["architecture"]
        elapsed = (
            round((time.time() - current["started_at"]) / 60, 1)
            if "started_at" in current
            else None
        )
        print(
            json.dumps(
                dict(
                    time=state["time_utc"],
                    waiting_for=args.phase,
                    architecture=current.get("status"),
                    arm=current.get("arm"),
                    arm_elapsed_minutes=elapsed,
                    family=state["family_pipeline"].get("status"),
                    gpu=gpu,
                )
            ),
            flush=True,
        )
        error = failure(state)
        if error:
            raise RuntimeError(error)
        if args.once or complete(args.phase, state):
            text = markdown(args.phase, state)
            (args.output / (args.phase + ".md")).write_text(text)
            (args.output / (args.phase + ".json")).write_text(
                json.dumps(state, indent=2) + "\n"
            )
            if os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
                    stream.write(text)
            print(
                "OBSERVED_COMPLETE" if not args.once else "SNAPSHOT_ONLY",
                args.phase,
                flush=True,
            )
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
