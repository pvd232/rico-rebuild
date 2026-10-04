"""Wait for the ordered suite, independently confirm its final pair, report all arms.

Run separately from the pinned training checkout. This never selects using HOLD.
Source-only changes may be developed in a separate worktree while it waits.
"""

import argparse
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
from viper import execution
from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import GcsStageResultSnapshotRef, ResolvedFileRef
from viper.serialization import parse_yaml_bytes


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


def factorial(report, split):
    """Paired contrasts over the four cells; no HOLD-driven selection."""
    arrays = {}
    reference = None
    for name in ("full", "no_graph", "no_process", "neither"):
        with np.load(
            report / ("S8_" + name) / (split + "_predictions.npz"), allow_pickle=False
        ) as z:
            axis = {k: z[k].copy() for k in ("perts", "genes", "target")}
            if reference is None:
                reference = axis
            else:
                for key in axis:
                    np.testing.assert_array_equal(axis[key], reference[key])
            x = np.asarray(z["prediction"], np.float64)
            y = np.asarray(z["target"], np.float64)
            x = x - x.mean(1, keepdims=True)
            y = y - y.mean(1, keepdims=True)
            arrays[name] = (x * y).sum(1) / np.maximum(
                np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-8
            )
    f, g, p, n = (arrays[k] for k in ("full", "no_graph", "no_process", "neither"))
    contrasts = dict(
        graph_main_effect=0.5 * ((f - g) + (p - n)),
        process_main_effect=0.5 * ((f - p) + (g - n)),
        interaction=f - g - p + n,
        graph_with_process=f - g,
        process_with_graph=f - p,
    )
    out = {}
    for name, values in contrasts.items():
        rng = np.random.default_rng(20261003)
        boot = np.concatenate(
            [
                values[rng.integers(len(values), size=(200, len(values)))].mean(1)
                for _ in range(50)
            ]
        )
        out[name] = dict(
            mean=float(values.mean()),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            per_identity=dict(zip(map(str, reference["perts"]), map(float, values))),
        )
    return dict(
        split=split,
        descriptive=True,
        selection_used=False,
        paired=True,
        resamples=10000,
        contrasts=out,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--controller-pid", type=int, required=True)
    p.add_argument("--name", default="rico_clean_suite_20261003")
    p.add_argument(
        "--study", choices=["architecture", "family"], default="architecture"
    )
    p.add_argument("--shutdown", action="store_true")
    a = p.parse_args()
    root = a.root
    family = a.study == "family"
    report = (
        root
        / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
        / a.name
    )
    while True:
        try:
            os.kill(a.controller_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(30)
    status = json.loads((report / "status.json").read_text())
    if status["status"] != (
        "family_candidates_complete" if family else "architecture_factorial_complete"
    ):
        write(
            report / "postflight_status.json",
            dict(status="waiting_for_controller_repair", controller_status=status),
        )
        return
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cloud = ViperCloud(
        root, GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper")
    )
    destination = ViperCloudDestination(owner="pvd232", workspace="rico_rebuild")

    def publish():
        files = {
            str(p.relative_to(root)): p
            for p in report.rglob("*")
            if p.is_file()
            and p.suffix in (".json", ".md")
            and p.name != "postflight_cloud_refs.json"
        }
        refs = cloud.resolved_files(destination, files)
        for ref in refs.values():
            cloud.verify_file(ref)
        write(
            report / "postflight_cloud_refs.json",
            {k: v.model_dump(mode="json") for k, v in refs.items()},
        )

    try:
        confirmations = (
            json.loads((report / "confirmations.json").read_text())
            if (report / "confirmations.json").exists()
            else {}
        )
        for arm in (
            ("F64_prepared", "F64_biological")
            if family
            else ("S7_clean", "S7_combined")
        ):
            if confirmations.get(arm, {}).get("status") == "verified":
                continue
            info = json.loads((report / arm / "result.json").read_text())
            experiment = a.name + "_" + arm.lower()
            write(
                report / "postflight_status.json",
                dict(status="independent_confirmation", arm=arm),
            )
            result = execution.benchmark(
                root,
                root / info["candidate"],
                root / "benchmarks" / (experiment + ".spec.yaml"),
            )
            confirmations[arm] = dict(
                status=result.status, path=str(result.path.relative_to(root))
            )
            write(report / "confirmations.json", confirmations)
            publish()
            if result.status != "verified":
                raise RuntimeError("Independent parity failed: " + arm)
        arms = json.loads((report / "all_arms.json").read_text())
        hold = []
        for arm in arms:
            run = (root / arm["candidate"]).parent
            terminal = parse_yaml_bytes((run / "resolved.yaml").read_bytes())
            attempt_id = terminal["successful_attempt_id"]
            attempt = parse_yaml_bytes(
                (run / "attempts" / str(attempt_id) / "resolved.yaml").read_bytes()
            )
            stage = next(
                s
                for s in attempt["resolved_stages"]
                if s["stage_id"] == "evaluate_response"
            )
            snapshot = GcsStageResultSnapshotRef(**stage["snapshot"])
            source = ViperCloud.for_snapshot(root, snapshot)
            files = [
                f
                for f in source.list_files(snapshot)
                if "/artifacts/evaluate_response/predictions/" in f.path
                and f.path.endswith(".npz")
            ]
            if len(files) != 1:
                raise ValueError("Ambiguous HOLD prediction artifact")
            f = files[0]
            ref = ResolvedFileRef(
                sha256=f.sha256,
                bytes=f.bytes,
                stored_at=source.file_ref(snapshot, f.path),
            )
            path = report / arm["label"] / "hold_predictions.npz"
            source.fetch_to_path(ref, path)
            with np.load(path, allow_pickle=False) as z:
                x = torch.as_tensor(z["prediction"], dtype=torch.float64)
                y = torch.as_tensor(z["target"], dtype=torch.float64)
                x = x - x.mean(1, keepdim=True)
                y = y - y.mean(1, keepdim=True)
                rows = (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-8)
                if not torch.isfinite(rows).all():
                    raise ValueError("Nonfinite HOLD metrics")
                hold.append(
                    dict(
                        arm=arm["label"],
                        pearson_delta=float(rows.mean()),
                        prediction_ref=ref.model_dump(mode="json"),
                    )
                )
        write(report / "hold_descriptive.json", hold)
        if not family:
            contrasts = {split: factorial(report, split) for split in ("tune", "hold")}
            write(report / "factorial_contrasts.json", contrasts)
        by_label = {r["arm"]: r for r in hold}
        lines = [
            "# "
            + ("Family64 replacement" if family else "Clean architecture suite")
            + " — measured results",
            "",
            "All architecture choices used TUNE only. HOLD below is descriptive development evidence.",
            "The final selected-package and clean-baseline runs passed independent VIPER confirmation.",
            (
                "Family64 paths were replaced in the biological candidate; remaining prepared dependencies are documented in FAMILY_METHODS.md."
                if family
                else "Family64 replacement is still a separate pending study; this report covers steps 2–7 and the contribution factorial."
            ),
            "",
            "| Arm | TUNE PD | HOLD PD | Selected pass | Completed passes | Termination |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for arm in arms:
            lines.append(
                f"| {arm['label']} | {arm['tune']:.9f} | {by_label[arm['label']]['pearson_delta']:.9f} | {arm['selected_epoch']} | {arm['completed_passes']} | {arm['termination']} |"
            )
        frozen = json.loads(
            (
                report
                / ("architecture_source.json" if family else "frozen_architecture.json")
            ).read_text()
        )
        lines += [
            "",
            "Frozen architecture: `"
            + json.dumps(frozen["architecture"], sort_keys=True)
            + "`.",
            "",
            "Budgets ending at pass 32 are exhausted budgets; they are not evidence of convergence. Paired TUNE intervals and every selection decision are retained in decisions.json. Prepared response basis, Interaction112 and graph assets remain dependencies.",
        ]
        if not family:
            lines += [
                "",
                "The graph/process factorial reports paired main effects and interaction in factorial_contrasts.json. Positive interaction means the joint effect exceeds the sum of the two isolated effects on the PD scale. These contrasts are descriptive and do not change the frozen architecture.",
            ]
        (report / "RESULTS.md").write_text("\n".join(lines) + "\n")
        write(
            report / "postflight_status.json",
            dict(
                status="family_verified" if family else "architecture_verified",
                family64_replacement="verified_candidate_study"
                if family
                else "pending",
                finished_at=time.time(),
            ),
        )
        publish()
        tracked = [
            "RESULTS.md",
            "all_arms.json",
            "decisions.json",
            "hold_descriptive.json",
            "confirmations.json",
            "postflight_cloud_refs.json",
        ]
        tracked += (
            ["architecture_source.json", "family_decision.json"]
            if family
            else ["frozen_architecture.json"]
        )
        if not family:
            tracked.append("factorial_contrasts.json")
        paths = [str((report / name).relative_to(root)) for name in tracked]
        subprocess.run(["git", "add", "--", *paths], cwd=root, check=True)
        changed = subprocess.run(
            ["git", "diff", "--cached", "--quiet"], cwd=root
        ).returncode
        if changed:
            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    "Record " + a.study + " results and independent VIPER confirmation",
                ],
                cwd=root,
                check=True,
            )
        branch = (
            "feat/family-memberships-20261003"
            if family
            else "feat/clean-architecture-suite-20261003"
        )
        subprocess.run(["git", "fetch", "origin", branch], cwd=root, check=True)
        subprocess.run(
            ["git", "merge", "--no-edit", "origin/" + branch], cwd=root, check=True
        )
        subprocess.run(
            ["git", "push", "origin", "HEAD:" + branch], cwd=root, check=True
        )
        if a.shutdown:
            owners = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).splitlines()
            if all(
                not pid.strip() or pid.strip() == str(os.getpid()) for pid in owners
            ):
                subprocess.run(["sudo", "-n", "shutdown", "-h", "+2"], check=True)
    except BaseException:
        write(
            report / "postflight_failure.json",
            dict(traceback=traceback.format_exc(), time=time.time()),
        )
        publish()
        raise


if __name__ == "__main__":
    main()
