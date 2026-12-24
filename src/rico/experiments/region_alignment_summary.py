"""Verify and aggregate paired native outer-FIT results without reading targets."""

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

from rico.domain.mil.fit_folds import fold_partition
from rico.experiments.region_alignment import SEEDS, WEIGHT
from rico.stages.mil.published_fit import read_partition


def read_packet(folder: Path, axis: dict[str, list[str]]) -> dict[str, Any]:
    """Verify compact receipt/score and ordered held-fold membership."""
    results = {}
    pair_checks: dict[str, Any] = {}
    for fold in range(3):
        fold_folder = folder / f"fold{fold}-evidence"
        for line in (fold_folder / "fold_receipt.sha").read_text().splitlines():
            expected, name = line.split()
            if (
                hashlib.sha256((fold_folder / name).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError("Fold diagnostic receipt differs")
        pair_checks.update(
            json.loads((fold_folder / "pair_diagnostics.json").read_text())
        )
        perts = fold_partition(axis, fold)["hold"][:-354]
        for seed in SEEDS:
            for arm in ("control", "aligned"):
                name = f"fold{fold}_{seed}_{arm}"
                packet = folder / f"fold{fold}-evidence" / name
                for line in (packet / "receipt.sha").read_text().splitlines():
                    expected, filename = line.split()
                    if (
                        hashlib.sha256((packet / filename).read_bytes()).hexdigest()
                        != expected
                    ):
                        raise ValueError("Compact receipt differs: " + name)
                j = json.loads((packet / "score.json").read_text())
                report = json.loads((packet / "native_report.json").read_text())
                retention = json.loads((packet / "retention.json").read_text())
                if (
                    (j["fold"], j["seed"], j["alignment_weight"])
                    != (fold, seed, WEIGHT if arm == "aligned" else 0.0)
                    or j["perts"] != perts
                    or j["original_tune_hold_access"]
                    or any(j[k] != v for k, v in report.items())
                    or j["checkpoint_sha256"] != retention["model_remote"]["sha256"]
                    or not retention["no_checkpoints_or_targets_in_packet"]
                ):
                    raise ValueError(
                        "Fold result differs from declared intent: " + name
                    )
                np.testing.assert_allclose(
                    j["outer_pearson"],
                    np.mean(j["measurements"]["on"]["pearson"]),
                    rtol=0,
                    atol=1e-14,
                )
                results[name] = j
    if len(pair_checks) != 9 or not all(
        r["teacher_initial_equal"]
        and r["model_initial_equal"]
        and r["random_streams_equal"]
        for r in pair_checks.values()
    ):
        raise ValueError("Matched source or random stream differs")
    return dict(axis=axis, results=results, pair_checks=pair_checks)


def interval(delta: np.ndarray) -> list[float]:
    """Conditional paired perturbation bootstrap; seeds averaged before sampling."""
    rng = np.random.default_rng(123465)
    pieces = []
    for start in range(0, 20000, 256):
        sample = rng.integers(0, len(delta), (min(256, 20000 - start), len(delta)))
        pieces.append(delta[sample].mean(1))
    return np.quantile(np.concatenate(pieces), [0.025, 0.975]).tolist()


def describe_strata(
    names: list[str],
    fits: dict[str, dict[str, np.ndarray]],
    published_names: tuple[str, ...],
) -> dict[str, Any]:
    published = set(published_names)
    strata = {}
    if published:
        if len(published) != 733 or not published <= set(names):
            raise ValueError("Published membership differs")
        mask = np.asarray([name in published for name in names])
        for key, selected in (("published_733", mask), ("additional_970", ~mask)):
            strata[key] = {
                arm: {k: float(v[:, selected].mean()) for k, v in metrics.items()}
                for arm, metrics in fits.items()
            }
    return strata


def summarize(packet: dict[str, Any]) -> dict[str, Any]:
    axis, results = packet["axis"], packet["results"]
    names = axis["fit"]
    n = len(names)
    fits = {}
    inner = {}
    runs = {}
    for arm in ("control", "aligned"):
        per_seed = []
        for seed in SEEDS:
            record = {}
            seen = set()
            for fold in range(3):
                j = results[f"fold{fold}_{seed}_{arm}"]
                perts = j["perts"]
                if seen & set(perts):
                    raise ValueError("Duplicate outer query")
                seen.update(perts)
                rows = np.asarray([names.index(p) for p in perts])
                inner[f"fold{fold}_{seed}_{arm}"] = dict(
                    pearson=j["inner_pearson"], epoch=j["epoch"]
                )
                runs[f"fold{fold}_{seed}_{arm}"] = j["run_id"]
                for mode, metrics in j["measurements"].items():
                    for metric_name, values in metrics.items():
                        arr = record.setdefault(
                            f"{mode}_{metric_name}", np.zeros(n, dtype=np.float64)
                        )
                        arr[rows] = values
            if seen != set(names):
                raise ValueError("Missing outer query")
            per_seed.append(record)
        fits[arm] = {k: np.stack([r[k] for r in per_seed]) for k in per_seed[0]}
    paired = fits["aligned"]["on_pearson"] - fits["control"]["on_pearson"]
    ci = interval(paired.mean(0))
    region = {
        arm: float((v["on_pearson"] - v["off_pearson"]).mean())
        for arm, v in fits.items()
    }
    seed_delta = paired.mean(1).tolist()
    passed = bool(min(seed_delta) > 0 and ci[0] > 0 and region["aligned"] > 0)
    strata = describe_strata(names, fits, packet.get("published_fit_names", ()))
    return dict(
        source_runs=runs,
        pair_checks=packet.get("pair_checks", {}),
        membership_strata_descriptive=strata,
        inner=inner,
        seeds=list(SEEDS),
        perturbation_count=n,
        outer={
            arm: {k: float(v.mean()) for k, v in metrics.items()}
            for arm, metrics in fits.items()
        },
        region_on_minus_off=region,
        seed_delta=seed_delta,
        paired_delta=float(paired.mean()),
        interval=ci,
        advance=passed,
        perturbations=names,
        per_query_seed_delta=paired.tolist(),
        original_tune_hold_access=False,
    )


@metric(metric_id="region_alignment_outer_fit_paired_delta")
def paired_delta(report: Readable) -> float:
    return float(json.loads(report.read_text())["paired_delta"])


@diagnostic(config=DiagnosticConfig)
def aggregate(context: StageContext[DiagnosticConfig]) -> None:
    packet = json.loads(context.input_file("packet").read_text())
    context.outputs["report"].write_text(
        json.dumps(summarize(packet), indent=2, allow_nan=False) + "\n"
    )


def run(root: Path, folder: Path) -> Path:
    axis = json.loads(
        (root / "experiments/graph_diagnostics/fit_fold_axis.json").read_text()
    )
    packet = read_packet(root / folder, axis)
    partition = read_partition(
        (root / "configs/inputs/txpert_partition.json").read_bytes()
    )
    packet["published_fit_names"] = list(partition.fit)
    source = folder / "verified_scores.json"
    (root / source).write_text(json.dumps(packet, indent=2) + "\n")
    m = measure(
        paired_delta,
        dependencies=(
            MetricDependency(source="artifact", name="report", data_role=DataRole.TEST),
        ),
        comparator=FloatComparator(mode="exact"),
    )
    declaration = stage(
        aggregate,
        stage_id="aggregate_region_alignment_outer_fit",
        inputs={
            "packet": input("packet", path=source.as_posix(), data_role=DataRole.TEST)
        },
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        computations=(m,),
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
            raise RuntimeError("Aggregate failed native verification")
        (root / folder / "aggregate.json").write_bytes(
            result.outputs["report"].read_bytes()
        )
        print(result.path, flush=True)
        return result.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder", type=Path, default=Path(".viper/repair/region_alignment")
    )
    args = parser.parse_args()
    run(Path.cwd(), args.folder)
