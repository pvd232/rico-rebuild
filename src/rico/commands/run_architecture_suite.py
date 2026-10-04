"""Ordered, resumable TUNE-only architecture decisions over pinned VIPER runs.

Each arm is a fresh subprocess; its complete artifacts are cloud-backed before
local eviction. HOLD is never loaded by the selection code. Results are written
atomically after each arm and comparison so an interrupted controller can resume.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from viper._cloud import GcsRepository, ViperCloudDestination
from viper.cloud import ViperCloud
from viper.references import ResolvedRunRef
from viper.retention import evict_cloud_backed_run_files
from viper.serialization import parse_yaml_bytes

BASE = dict(
    seed=123460,
    predictor_passes=32,
    minimum_passes=0,
    teacher_initial_epochs=25,
    program_rank=32,
    plateau_patience=3,
)
ARCH_KEYS = (
    "program_fields",
    "ag_context",
    "loading_conditioner",
    "process_fallback",
    "propagation_depth",
    "heterograph_enabled",
    "program_enabled",
    "identity_encoder",
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def pearson_rows(prediction, target):
    a, b = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8
    )


def paired(reference, candidate):
    """Paired perturbation bootstrap; exact identities and target arrays required."""
    with (
        np.load(reference, allow_pickle=False) as r,
        np.load(candidate, allow_pickle=False) as c,
    ):
        for key in ("perts", "genes", "target"):
            np.testing.assert_array_equal(r[key], c[key])
        delta = pearson_rows(c["prediction"], c["target"]) - pearson_rows(
            r["prediction"], r["target"]
        )
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite paired observations")
        rng = np.random.default_rng(20261003)
        boot = np.concatenate(
            [
                delta[rng.integers(len(delta), size=(200, len(delta)))].mean(1)
                for _ in range(50)
            ]
        )
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return dict(
            delta=float(delta.mean()),
            ci95=[float(lo), float(hi)],
            n=len(delta),
            resamples=10000,
            bootstrap_seed=20261003,
            positive=bool(delta.mean() >= 0.0005 and lo > 0),
            per_identity=dict(zip(map(str, r["perts"]), map(float, delta))),
        )


class Suite:
    def __init__(self, root, name):
        self.root = root.resolve()
        self.name = name
        self.report = (
            self.root
            / "archive/reports/direct_mil_gap/regulatory_priors/architecture_cleanup"
            / name
        )
        self.report.mkdir(parents=True, exist_ok=True)
        self.source = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        self.cloud = ViperCloud(
            root,
            GcsRepository(bucket="mantra-mlfg-prod-uscentral1-8e7a", prefix="viper"),
        )
        self.destination = ViperCloudDestination(
            owner="pvd232", workspace="rico_rebuild"
        )
        self.results = []
        self.decisions = []

    def publish(self):
        files = {
            str(p.relative_to(self.root)): p
            for p in self.report.rglob("*")
            if p.is_file()
            and p.suffix in (".json", ".npz")
            and p.name != "cloud_receipts.json"
        }
        refs = self.cloud.resolved_files(self.destination, files)
        for ref in refs.values():
            self.cloud.verify_file(ref)
        write(
            self.report / "cloud_receipts.json",
            {k: v.model_dump(mode="json") for k, v in refs.items()},
        )

    def arm(self, label, architecture, seed=123460, reference=None):
        out = self.report / label
        receipt = out / "result.json"
        config = dict(BASE, **architecture, seed=seed)
        if reference is not None:
            config["reference_curve"] = reference["curve"]
        if receipt.exists():
            result = json.loads(receipt.read_text())
            if result["config"] != config or result["source"] != self.source:
                raise ValueError("Resume source or configuration changed: " + label)
        else:
            out.mkdir(parents=True, exist_ok=True)
            write(out / "config.json", config)
            experiment = self.name + "_" + label.lower()
            write(
                self.report / "status.json",
                dict(
                    status="training",
                    arm=label,
                    source=self.source,
                    pid=os.getpid(),
                    started_at=time.time(),
                    budget=32,
                    minimum_passes=0,
                ),
            )
            print("START_ARM", label, flush=True)
            command = [
                sys.executable,
                "-m",
                "rico.commands.publish_shared_program_benchmark",
                "--root",
                str(self.root),
                "--experiment-id",
                experiment,
                "--config",
                str(out / "config.json"),
                "--candidate-only",
            ]
            with (out / "run.log").open("w") as log:
                subprocess.run(
                    command,
                    cwd=self.root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            info = json.loads((self.root / (experiment + "_result.json")).read_text())
            run = (self.root / info["candidate"]).parent
            record_path = (
                run
                / "archive/exports/train_shared_program/training_record/training/training.json"
            )
            record = json.loads(record_path.read_text())
            write(out / "training.json", record)
            prediction = (
                run
                / "archive/exports/train_shared_program/selection_predictions/training/tune_predictions.npz"
            )
            (out / "tune_predictions.npz").write_bytes(prediction.read_bytes())
            result = dict(
                label=label,
                source=self.source,
                config=config,
                **info,
                tune=record["selection"]["value"],
                selected_epoch=record["selected_epoch"],
                termination=record["termination"],
                completed_passes=record["completed_passes"],
                curve=[r["metrics"]["pearson_delta"] for r in record["history"]],
                predictions=str((out / "tune_predictions.npz").relative_to(self.root)),
                terminal_ref=parse_yaml_bytes((run / "resolved.ref.yaml").read_bytes()),
            )
            write(receipt, result)
            self.publish()  # retain small selection evidence before artifact eviction
            eviction = evict_cloud_backed_run_files(
                self.root, ResolvedRunRef.model_validate(result["terminal_ref"])
            )
            write(out / "eviction.json", eviction.model_dump(mode="json"))
            print(
                "FINISHED_ARM", label, result["tune"], result["termination"], flush=True
            )
        self.results.append(result)
        write(self.report / "all_arms.json", self.results)
        return result

    def comparison(self, reference, candidate):
        evidence = paired(
            self.root / reference["predictions"], self.root / candidate["predictions"]
        )
        evidence.update(
            reference=reference["label"],
            candidate=candidate["label"],
            selection_split="tune",
        )
        # Borderline positive effects require a second fresh, matched seed.
        if evidence["delta"] >= 0.0005 and not evidence["positive"]:
            arch = lambda r: {k: v for k, v in r["config"].items() if k in ARCH_KEYS}
            r2 = self.arm(reference["label"] + "_s123461", arch(reference), 123461)
            c2 = self.arm(candidate["label"] + "_s123461", arch(candidate), 123461)
            second = paired(
                self.root / r2["predictions"], self.root / c2["predictions"]
            )
            evidence["second_seed"] = second
            evidence["positive"] = second["delta"] > 0
        self.decisions.append(evidence)
        write(self.report / "decisions.json", self.decisions)
        self.publish()
        return evidence

    def choose(self, baseline, candidates):
        accepted = [baseline]
        for candidate in candidates:
            if self.comparison(baseline, candidate)["positive"]:
                accepted.append(candidate)
        return max(accepted, key=lambda r: r["tune"])

    @staticmethod
    def architecture(result):
        return {k: v for k, v in result["config"].items() if k in ARCH_KEYS}

    def run(self):
        scalar = self.arm("S2_scalar", {})
        eight = self.arm("S2_eight", {"program_fields": 8}, reference=scalar)
        full = self.arm("S2_full32", {"program_fields": 33}, reference=scalar)
        selected = self.choose(scalar, [eight, full])
        arch = self.architecture(selected)
        affine = self.arm(
            "S3_affine", dict(arch, ag_context="affine"), reference=selected
        )
        off = self.arm(
            "S3_context_off", dict(arch, ag_context="off"), reference=selected
        )
        selected = self.choose(selected, [affine, off])
        arch = self.architecture(selected)
        zero = self.arm(
            "S4_loading_zero",
            dict(arch, loading_conditioner="zero"),
            reference=selected,
        )
        real = self.arm(
            "S4_loading_real",
            dict(arch, loading_conditioner="real"),
            reference=selected,
        )
        shuffled = self.arm(
            "S4_loading_shuffled",
            dict(arch, loading_conditioner="shuffled"),
            reference=selected,
        )
        self.comparison(zero, real)
        self.comparison(shuffled, real)
        selected = self.choose(selected, [zero, real])
        arch = self.architecture(selected)
        fallback = self.arm(
            "S5_evidence_fallback",
            dict(arch, process_fallback="evidence_shared"),
            reference=selected,
        )
        selected = self.choose(selected, [fallback])
        arch = self.architecture(selected)
        propagation = self.arm(
            "S6_propagation12", dict(arch, propagation_depth=12), reference=selected
        )
        selected = self.choose(selected, [propagation])
        arch = self.architecture(selected)
        # An untouched second seed tests the entire selected package, not its parts.
        clean = self.arm("S7_clean", {}, 123462)
        combined = self.arm("S7_combined", arch, 123462)
        evidence = self.comparison(clean, combined)
        chosen = combined if evidence["positive"] else clean
        arch = self.architecture(chosen)
        write(
            self.report / "frozen_architecture.json",
            dict(
                architecture=arch,
                source=self.source,
                selected_from=chosen["label"],
                combined_evidence=evidence,
                confirmation_required=True,
                HOLD_used_for_selection=False,
            ),
        )
        for label, graph, process in [
            ("full", True, True),
            ("no_graph", False, True),
            ("no_process", True, False),
            ("neither", False, False),
        ]:
            self.arm(
                "S8_" + label,
                dict(arch, heterograph_enabled=graph, program_enabled=process),
                123463,
            )
        write(
            self.report / "status.json",
            dict(
                status="architecture_factorial_complete",
                source=self.source,
                family64_replacement="pending separate dependency-aware implementation",
                finished_at=time.time(),
            ),
        )
        self.publish()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--name", default="rico_clean_suite_20261003")
    args = p.parse_args()
    suite = Suite(args.root, args.name)
    try:
        suite.run()
    except BaseException:
        write(
            suite.report / "failure.json",
            dict(time=time.time(), traceback=traceback.format_exc()),
        )
        write(
            suite.report / "status.json",
            dict(status="failed", source=suite.source, time=time.time()),
        )
        suite.publish()
        raise


if __name__ == "__main__":
    main()
