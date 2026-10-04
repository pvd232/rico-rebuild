"""Apply the user-requested TUNE plateau policy without restarting a live fit.

Run with the original training checkout on PYTHONPATH. Only the controller is
replaced; source, completed configs and artifacts remain pinned and unchanged.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from viper.references import ResolvedRunRef
from viper.retention import evict_cloud_backed_run_files
from viper.serialization import parse_yaml_bytes

from rico.commands import run_architecture_suite as controller
from rico.domain.shared_program.stopping import stop_reason


def audit(result):
    config = dict(result["config"], minimum_passes=0, plateau_patience=3)
    config.setdefault("reference_curve", ())
    config.setdefault("negative_margin", 0.003)
    recipe = SimpleNamespace(**config)
    curve = result["curve"]
    cutoff = len(curve)
    reason = result["termination"]
    for n in range(1, len(curve) + 1):
        reason = stop_reason(curve[:n], recipe)
        if reason:
            cutoff = n
            break
    selected_in_prefix = max(range(cutoff), key=lambda i: curve[i]) + 1
    compatible = selected_in_prefix == result["selected_epoch"]
    return dict(
        label=result["label"],
        original_patience=result["config"]["plateau_patience"],
        original_passes=result["completed_passes"],
        would_stop_at=cutoff,
        would_stop_reason=reason or "budget_exhausted",
        selected_checkpoint_unchanged=compatible,
        selected_epoch=result["selected_epoch"],
    )


class EarlyStoppingSuite(controller.Suite):
    def arm(self, label, architecture, seed=123460, reference=None):
        receipt = self.report / label / "result.json"
        # Reuse historical receipts under their exact declared configuration;
        # never relabel a 32-pass run as early-stopped or relax source checks.
        patience = 3
        minimum = 0
        if receipt.exists():
            old = json.loads(receipt.read_text())
            proof = audit(old)
            controller.write(self.report / label / "no_minimum_audit.json", proof)
            if not proof["selected_checkpoint_unchanged"]:
                raise RuntimeError(
                    "A completed arm requires checkpoint recovery before reuse: "
                    + label
                )
            patience = old["config"]["plateau_patience"]
            minimum = old["config"]["minimum_passes"]
        previous = dict(controller.BASE)
        controller.BASE.update(plateau_patience=patience, minimum_passes=minimum)
        try:
            return super().arm(label, architecture, seed, reference)
        finally:
            controller.BASE.update(previous)


def adopt_finished_arm(suite, label):
    """Finish the old controller's reporting after its publisher exits cleanly."""
    out = suite.report / label
    if (out / "result.json").exists():
        return
    config = json.loads((out / "config.json").read_text())
    experiment = suite.name + "_" + label.lower()
    info = json.loads((suite.root / (experiment + "_result.json")).read_text())
    if info["status"] != "succeeded":
        raise RuntimeError("Current publisher did not succeed")
    run = (suite.root / info["candidate"]).parent
    record = json.loads(
        (
            run
            / "archive/exports/train_shared_program/training_record/training/training.json"
        ).read_text()
    )
    if record["seed"] != config["seed"]:
        raise ValueError("Live arm seed changed")
    controller.write(out / "training.json", record)
    (out / "tune_predictions.npz").write_bytes(
        (
            run
            / "archive/exports/train_shared_program/selection_predictions/training/tune_predictions.npz"
        ).read_bytes()
    )
    result = dict(
        label=label,
        source=suite.source,
        config=config,
        **info,
        tune=record["selection"]["value"],
        selected_epoch=record["selected_epoch"],
        termination=record["termination"],
        completed_passes=record["completed_passes"],
        curve=[r["metrics"]["pearson_delta"] for r in record["history"]],
        predictions=str((out / "tune_predictions.npz").relative_to(suite.root)),
        terminal_ref=parse_yaml_bytes((run / "resolved.ref.yaml").read_bytes()),
    )
    controller.write(out / "result.json", result)
    suite.publish()
    eviction = evict_cloud_backed_run_files(
        suite.root, ResolvedRunRef.model_validate(result["terminal_ref"])
    )
    controller.write(out / "eviction.json", eviction.model_dump(mode="json"))
    print("ADOPTED_FINISHED_ARM", label, result["tune"], flush=True)


def alive(pid):
    try:
        return Path("/proc", str(pid), "stat").read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--old-controller", type=int, required=True)
    p.add_argument("--name", default="rico_clean_suite_20261003")
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    suite = EarlyStoppingSuite(a.root, a.name)
    status = json.loads((suite.report / "status.json").read_text())
    if (
        status["pid"] != a.old_controller
        or status["status"] != "training"
        or status["source"] != suite.source
    ):
        raise RuntimeError("Controller state changed; inspect before handoff")
    command = Path("/proc", str(a.old_controller), "cmdline").read_bytes()
    if b"tools/resume_tune_early_stopping.py" not in command:
        raise RuntimeError("Unexpected old controller")
    # Preflight all completed results before pausing anything.
    proofs = [
        audit(json.loads(path.read_text()))
        for path in sorted(suite.report.glob("*/result.json"))
    ]
    if not all(r["selected_checkpoint_unchanged"] for r in proofs):
        raise RuntimeError("Historical selection differs under the requested rule")
    if a.audit_only:
        print(json.dumps(proofs, indent=2))
        return
    children = (
        Path("/proc", str(a.old_controller), "task", str(a.old_controller), "children")
        .read_text()
        .split()
    )
    if len(children) != 1:
        raise RuntimeError("Expected exactly one active publisher")
    label = status["arm"]
    old_stopped = False
    old_terminated = False

    def cancel(*args):
        raise KeyboardInterrupt("Early-stopping handoff interrupted")

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    try:
        os.kill(a.old_controller, signal.SIGSTOP)
        old_stopped = True
        # Re-read after SIGSTOP so the publisher cannot change underneath us.
        current = json.loads((suite.report / "status.json").read_text())
        current_children = (
            Path(
                "/proc",
                str(a.old_controller),
                "task",
                str(a.old_controller),
                "children",
            )
            .read_text()
            .split()
        )
        if current["arm"] != label or current_children != children:
            raise RuntimeError("Publisher changed at handoff boundary")
        amendment = dict(
            user_requested_at="2026-10-03T21:40:34Z",
            applied_at=time.time(),
            maximum_passes=32,
            minimum_passes=0,
            plateau_patience=3,
            minimum_meaningful_PD_improvement=0.0001,
            negative_rule="unchanged: four matched deficits >=0.003 plus stalled improvement",
            learning_rate_schedule="unchanged, tied to 32 passes",
            current_arm_finishes_declared_config=label,
            controller_source=str(Path(__file__).resolve()),
            controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            training_source=suite.source,
            completed_arm_audits=proofs,
        )
        controller.write(suite.report / "no_minimum_amendment.json", amendment)
        controller.write(
            suite.report / "status.json",
            dict(
                status="early_stopping_handoff",
                arm=label,
                pid=os.getpid(),
                source=suite.source,
                started_at=status["started_at"],
                budget=32,
                minimum_passes=0,
                plateau_patience=3,
            ),
        )
        print("WAITING_FOR_CURRENT_FIT", label, children, flush=True)
        deadline = time.monotonic() + 3600
        while any(alive(pid) for pid in children):
            if time.monotonic() > deadline:
                raise TimeoutError("Current publisher did not finish within one hour")
            time.sleep(5)
        os.kill(a.old_controller, signal.SIGKILL)
        old_terminated = True
        adopt_finished_arm(suite, label)
        proof = audit(json.loads((suite.report / label / "result.json").read_text()))
        if not proof["selected_checkpoint_unchanged"]:
            raise RuntimeError(
                "Current selected checkpoint requires recovery under early stopping"
            )
        controller.BASE.update(plateau_patience=3, minimum_passes=0)
        print("RESUMING_WITH_TUNE_EARLY_STOPPING", flush=True)
        original_write = controller.write

        def policy_write(path, value):
            if path.name == "status.json" and value.get("status") == "training":
                value = dict(
                    value,
                    minimum_passes=controller.BASE["minimum_passes"],
                    plateau_patience=controller.BASE["plateau_patience"],
                )
            original_write(path, value)

        controller.write = policy_write
        suite.run()
    except BaseException:
        controller.write(
            suite.report / "no_minimum_handoff_failure.json",
            dict(time=time.time(), traceback=traceback.format_exc()),
        )
        if old_stopped and not old_terminated:
            controller.write(suite.report / "status.json", status)
            os.kill(a.old_controller, signal.SIGCONT)
        else:
            controller.write(
                suite.report / "status.json",
                dict(status="failed", source=suite.source, time=time.time()),
            )
        raise


if __name__ == "__main__":
    main()
