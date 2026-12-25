"""Aggregate only matched, verified outer-FIT masked-proxy comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, execution
from viper.artifact_values import Readable
from viper.authoring import input, plan, stage
from viper.config import DiagnosticConfig
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic
from viper.storage import workflow

from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.experiments.region_alignment_summary import interval

ROOT = Path("experiments/graph_diagnostics")


def match(
    control: dict[str, Any],
    treatment: dict[str, Any],
    c: dict[str, Any],
    t: dict[str, Any],
) -> bool:
    """Check regenerated controls when historical matching was not proved."""
    return (
        c["seed"] == t["seed"]
        and c["architecture"] == t["architecture"]
        and c["basis_sha256"] == t["basis_sha256"]
        and c["teacher_initial_sha256"] == t["teacher_initial_sha256"]
        and all(
            c["initialization"][k] == t["initialization"][k]
            for k in ("common_core_sha256", "learned_identity_sha256")
        )
        and c["external_preparation"] == t["external_preparation"]
        and bool(c["history"] and t["history"])
        and all(
            a["stream_sha256"] == b["stream_sha256"]
            for a, b in zip(c["history"], t["history"])
        )
        and control["perts"] == treatment["perts"]
        and control["outer_truth_sha256"] == treatment["outer_truth_sha256"]
        and not control["original_tune_hold_access"]
        and not treatment["original_tune_hold_access"]
        and not c["HOLD_outcome_access"]
        and not t["HOLD_outcome_access"]
    )


def verified_score(scores: Path, stem: str) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt = json.loads((scores / f"{stem}_receipt.json").read_text())
    if not receipt["verified"]:
        raise ValueError("Native run did not verify")
    for name, digest in receipt["files"].items():
        if hashlib.sha256((scores / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Compact native score packet differs")
    report = json.loads((scores / f"{stem}.json").read_text())
    record = json.loads((scores / f"{stem}_training.json").read_text())
    if (
        report["run_id"] != receipt["run_id"]
        or report["checkpoint_sha256"] != receipt["native"]["model"]["sha256"]
    ):
        raise ValueError("Compact score and native model receipts disagree")
    return report, record


def read_packet(root: Path, scores: Path) -> dict[str, Any]:
    base = root / ROOT
    axis = json.loads((base / "fit_fold_axis.json").read_text())
    published = json.loads((root / "configs/inputs/txpert_partition.json").read_text())[
        "fit"
    ]
    pairs = []
    for fold in range(3):
        perts = fold_partition(axis, fold)["hold"][:-354]
        for seed in SEEDS:
            stem = f"fold{fold}_{seed}"
            treatment, record = verified_score(scores, f"{stem}_weighted")
            if (
                treatment["perts"] != perts
                or treatment["original_tune_hold_access"]
                or not treatment["masked_proxy_reliability"]
            ):
                raise ValueError("Treatment has incorrect FIT-only scope")
            if treatment["historical_match"]["matched"]:
                packet = base / f"prospective/evidence/fold{fold}/{stem}_control"
                for line in (packet / "receipt.sha").read_text().splitlines():
                    sha, name = line.split()
                    if hashlib.sha256((packet / name).read_bytes()).hexdigest() != sha:
                        raise ValueError("Historical compact score receipt differs")
                control = json.loads((packet / "score.json").read_text())
                c = json.loads((packet / "training.json").read_text())
                if treatment["historical_match"]["control_run"] != control["run_id"]:
                    raise ValueError("Historical control run differs")
            else:
                control, c = verified_score(scores, f"{stem}_control")
                if control["masked_proxy_reliability"]:
                    raise ValueError("Regenerated control was weighted")
            if not match(control, treatment, c, record):
                raise ValueError("Matched control failed identity checks")
            pairs.append(
                dict(
                    fold=fold,
                    seed=seed,
                    perts=perts,
                    control=control,
                    treatment=treatment,
                )
            )
    return dict(axis=axis, published=published, pairs=pairs)


def summarize(packet: dict[str, Any]) -> dict[str, Any]:
    names = packet["axis"]["fit"]
    lookup = {p: i for i, p in enumerate(names)}
    shape = (len(SEEDS), len(names))
    control = np.full(shape, np.nan)
    weighted = np.full(shape, np.nan)
    runs = []
    for pair in packet["pairs"]:
        i = SEEDS.index(pair["seed"])
        rows = [lookup[p] for p in pair["perts"]]
        if np.isfinite(control[i, rows]).any():
            raise ValueError("Repeated outer observations")
        c, t = pair["control"], pair["treatment"]
        control[i, rows] = c["measurements"]["on"]["pearson"]
        weighted[i, rows] = t["measurements"]["on"]["pearson"]
        runs.append(
            dict(
                fold=pair["fold"],
                seed=pair["seed"],
                control=c["run_id"],
                treatment=t["run_id"],
                control_inner=c["inner_pearson"],
                treatment_inner=t["inner_pearson"],
                control_outer=c["outer_pearson"],
                treatment_outer=t["outer_pearson"],
                control_epoch=c["epoch"],
                treatment_epoch=t["epoch"],
            )
        )
    if not (np.isfinite(control).all() and np.isfinite(weighted).all()):
        raise ValueError("Incomplete matched outer-FIT results")
    delta = weighted - control
    ci = interval(delta.mean(0))
    seed_delta = delta.mean(1).tolist()
    published = set(packet["published"])
    mask = np.asarray([p in published for p in names])
    return dict(
        control=float(control.mean()),
        weighted=float(weighted.mean()),
        paired_delta=float(delta.mean()),
        interval=ci,
        seed_delta=seed_delta,
        advance=bool(min(seed_delta) > 0 and ci[0] > 0),
        strata={
            label: dict(
                control=float(control[:, m].mean()),
                weighted=float(weighted[:, m].mean()),
                paired_delta=float(delta[:, m].mean()),
            )
            for label, m in (("published", mask), ("additional", ~mask))
        },
        runs=runs,
        original_tune_hold_access=False,
        perturbations=names,
        per_query_seed_delta=delta.tolist(),
    )


@metric(metric_id="masked_proxy_outer_fit_paired_delta")
def paired_delta(report: Readable) -> float:
    return float(json.loads(report.read_text())["paired_delta"])


@diagnostic(config=DiagnosticConfig)
def aggregate(context: StageContext[DiagnosticConfig]) -> None:
    packet = json.loads(context.input_file("packet").read_text())
    context.outputs["report"].write_text(
        json.dumps(summarize(packet), indent=2, allow_nan=False) + "\n"
    )


def run(root: Path, scores: Path, output_path: Path) -> None:
    packet = read_packet(root, scores)
    path = root / ".viper/repair/masked_proxy_aggregate.json"
    path.write_text(json.dumps(packet, allow_nan=False))
    declaration = stage(
        aggregate,
        stage_id="aggregate_masked_proxy_outer_fit",
        inputs={
            "packet": input(
                "packet",
                path=path.relative_to(root).as_posix(),
                data_role=DataRole.TEST,
            )
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        computations=(
            measure(
                paired_delta,
                dependencies=(
                    MetricDependency(
                        source="artifact", name="report", data_role=DataRole.TEST
                    ),
                ),
                comparator=FloatComparator(mode="exact"),
            ),
        ),
        reuse="never",
        file_access="declared",
    )
    with workflow(root, destination="local"):
        result = execution.run(
            plan(stage=declaration, output="report", framework="numpy", seed=123465),
            root=root,
        )
        if (
            result.status != "succeeded"
            or api.verify_run(run=result.path).status != "ok"
        ):
            raise RuntimeError("Matched outer-FIT aggregate did not verify")
        output_path.write_bytes(result.outputs["report"].read_bytes())
        print(
            result.path,
            hashlib.sha256(output_path.read_bytes()).hexdigest(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(Path.cwd(), args.scores, args.output)
