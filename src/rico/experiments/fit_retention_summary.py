"""Verify and aggregate the matched reliability-ranked FIT exclusion sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
from rico.experiments.fit_reliability_visualization import retention_figure, save_vector
from rico.experiments.region_alignment_summary import interval


if TYPE_CHECKING:
    from rico.experiments.fit_retention import Arm

ARMS: tuple[Arm, ...] = ("published", "top_half", "random_half")


def exact_blob(path: Path, proof: dict[str, Any]) -> dict[str, Any]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != proof["sha256"] or len(raw) != proof["bytes"]:
        raise ValueError(f"Native artifact differs: {path.name}")
    return json.loads(raw)


def read_treatment(
    scores: Path,
    fold: int,
    seed: int,
    arm: Arm,
    partition: dict[str, list[str]],
    selection: dict[str, Any],
    selection_sha256: str,
    published: set[str],
    control: dict[str, Any],
    original: dict[str, Any],
) -> dict[str, Any]:
    from rico.experiments.fit_retention import retained_membership

    stem = f"fold{fold}_{arm}_{seed}"
    score = json.loads((scores / f"{stem}_score.json").read_text())
    receipt = json.loads((scores / f"{stem}_receipt.json").read_text())
    native = receipt["native"]
    native_report = exact_blob(scores / f"{stem}_native_report.json", native["report"])
    original_record = exact_blob(
        scores / f"{stem}_native_training.json", native["training"]
    )
    if (
        not receipt["verified"]
        or receipt["run_id"] != score["run_id"]
        or native["model"]["sha256"] != score["checkpoint_sha256"]
    ):
        raise ValueError("Selected checkpoint receipt differs")
    if any(score[k] != v for k, v in native_report.items()):
        raise ValueError("Augmented report disagrees with native report")
    if original_record != json.loads((scores / f"{stem}_training.json").read_text()):
        raise ValueError("Training record differs from native bytes")
    retained = retained_membership(selection, published, fold, arm)
    scope = original_record["external_preparation"]
    expected_counts = (
        len(retained),
        82,
        len(partition["hold"]) + len(partition["fit"]) - len(retained),
    )
    if (
        original_record["architecture"] != original["architecture"]
        or original_record["seed"] != seed
        or not original_record["fresh_teacher"]
        or not original_record["fresh_predictor"]
        or original_record["HOLD_outcome_access"]
        or original_record["selection"]["split"] != "tune"
        or original_record["selection"]["metric"] != "pearson_delta"
        or original_record["selected_epoch"] != score["epoch"]
        or scope["original_tune_hold_outcomes_access"]
        or scope["hold_outcomes_in_training_inputs"]
        or scope["original_fold_fit"] != partition["fit"]
        or scope["retention_arm"] != arm
        or scope["fit_fold"] != fold
        or (scope["fit"], scope["tune"], scope["hold"]) != expected_counts
        or score["retained_fit"] != len(retained)
        or score["published_count"] != sum(n in published for n in retained)
        or score["additional_count"] != sum(n not in published for n in retained)
        or scope["retention_selection_sha256"] != selection_sha256
        or score["control_run"] != control["run_id"]
    ):
        raise ValueError(
            "Treatment architecture, selection or held-out membership differs"
        )
    return score


def read_packet(root: Path, scores: Path, selections: Path) -> dict[str, Any]:
    # These training modules configure CUDA at import. Keep the NumPy
    # aggregate stage's startup free of Torch-specific environment changes.
    from rico.experiments.fit_retention import ARMS as TRAINING_ARMS
    from rico.experiments.masked_proxy_reliability import AXIS, EVIDENCE, control_packet
    from rico.stages.mil.published_fit import read_partition

    if ARMS != TRAINING_ARMS:
        raise ValueError("Aggregation arms differ from the training protocol")
    axis = json.loads((root / AXIS).read_text())
    published = set(
        read_partition((root / "configs/inputs/txpert_partition.json").read_bytes()).fit
    )
    rows = []
    for fold in range(3):
        partition = fold_partition(axis, fold)
        selection = json.loads((selections / f"fold{fold}/selection.json").read_text())
        for seed in SEEDS:
            control, _ = control_packet(root, fold, seed)
            original = json.loads(
                (
                    root
                    / EVIDENCE
                    / f"fold{fold}/fold{fold}_{seed}_control/training.json"
                ).read_text()
            )
            for arm in ("full", *ARMS):
                if arm == "full":
                    score: dict[str, Any] = dict(
                        control,
                        arm=arm,
                        retained_fit=len(partition["fit"]),
                        retained_fraction=1.0,
                    )
                else:
                    score = read_treatment(
                        scores,
                        fold,
                        seed,
                        arm,
                        partition,
                        selection,
                        hashlib.sha256(
                            (selections / f"fold{fold}/selection.json").read_bytes()
                        ).hexdigest(),
                        published,
                        control,
                        original,
                    )
                if (
                    score["fold"] != fold
                    or score["seed"] != seed
                    or score["perts"] != partition["hold"][:-354]
                    or score["outer_truth_sha256"] != control["outer_truth_sha256"]
                    or score["original_tune_hold_access"]
                ):
                    raise ValueError("Outer comparison axes differ")
                per = np.asarray(score["measurements"]["on"]["pearson"])
                p = np.asarray([n in published for n in score["perts"]])
                if (
                    not np.isfinite(per).all()
                    or abs(per.mean() - score["outer_pearson"]) > 1e-12
                ):
                    raise ValueError("Outer score differs from query measurements")
                rows.append(
                    dict(
                        arm=arm,
                        fold=fold,
                        seed=seed,
                        run_id=score["run_id"],
                        selected_epoch=score["epoch"],
                        inner_pearson=score["inner_pearson"],
                        outer_pearson=score["outer_pearson"],
                        retained_fit=score["retained_fit"],
                        retained_fraction=score["retained_fraction"],
                        published_pearson=float(per[p].mean()),
                        extra_pearson=float(per[~p].mean()),
                        per_query=per.tolist(),
                        perts=score["perts"],
                    )
                )
    return dict(axis=axis, published=sorted(published), runs=rows)


def summarize(packet: dict[str, Any]) -> dict[str, Any]:
    names = packet["axis"]["fit"]
    lookup = {p: i for i, p in enumerate(names)}
    arrays = {arm: np.full((len(SEEDS), len(names)), np.nan) for arm in ("full", *ARMS)}
    inner: dict[str, list[float]] = {arm: [] for arm in arrays}
    for row in packet["runs"]:
        arm = row["arm"]
        i = SEEDS.index(row["seed"])
        ids = [lookup[n] for n in row["perts"]]
        if np.isfinite(arrays[arm][i, ids]).any():
            raise ValueError("Repeated arm/query observation")
        arrays[arm][i, ids] = row["per_query"]
        inner[arm].append(row["inner_pearson"])
    if not all(np.isfinite(a).all() and len(inner[k]) == 9 for k, a in arrays.items()):
        raise ValueError("Incomplete matched retention sweep")
    pub = set(packet["published"])
    mask = np.asarray([n in pub for n in names])
    summaries = {
        arm: dict(
            inner=float(np.mean(inner[arm])),
            outer=float(a.mean()),
            published=float(a[:, mask].mean()),
            additional=float(a[:, ~mask].mean()),
            seed_means=a.mean(1).tolist(),
        )
        for arm, a in arrays.items()
    }
    contrasts = {}
    for left, right in (
        ("published", "full"),
        ("top_half", "full"),
        ("random_half", "full"),
        ("top_half", "random_half"),
    ):
        d = arrays[left] - arrays[right]
        contrasts[f"{left}_minus_{right}"] = dict(
            delta=float(d.mean()),
            interval=interval(d.mean(0)),
            seed_delta=d.mean(1).tolist(),
            published=float(d[:, mask].mean()),
            additional=float(d[:, ~mask].mean()),
        )
    return dict(
        arms=summaries,
        contrasts=contrasts,
        runs=packet["runs"],
        original_tune_hold_access=False,
    )


@metric(metric_id="fit_retention_top_minus_random")
def top_minus_random(report: Readable) -> float:
    return float(
        json.loads(report.read_text())["contrasts"]["top_half_minus_random_half"][
            "delta"
        ]
    )


@diagnostic(config=DiagnosticConfig)
def aggregate(context: StageContext[DiagnosticConfig]) -> None:
    packet = json.loads(context.input_file("packet").read_text())
    report = summarize(packet)
    context.outputs["report"].write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    rows = report["runs"]
    fig = retention_figure(
        [r for r in rows if r["arm"] != "full"], [r for r in rows if r["arm"] == "full"]
    )
    save_vector(fig, {key: context.outputs[key] for key in ("svg", "pdf", "png")})


def run(root: Path, scores: Path, selections: Path, destination: Path) -> None:
    packet = read_packet(root, scores, selections)
    path = selections / "aggregate_packet.json"
    path.write_text(json.dumps(packet, allow_nan=False))
    declaration = stage(
        aggregate,
        stage_id="aggregate_fit_retention",
        inputs={
            "packet": input(
                "packet",
                path=path.relative_to(root).as_posix(),
                data_role=DataRole.TEST,
            )
        },
        outputs={
            k: output(relative_path=f"retention.{ext}", data_role=DataRole.TEST)
            for k, ext in (
                ("report", "json"),
                ("svg", "svg"),
                ("pdf", "pdf"),
                ("png", "png"),
            )
        },
        computations=(
            measure(
                top_minus_random,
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
        checked = api.verify_run(run=result.path)
        if result.status != "succeeded" or checked.status != "ok":
            raise RuntimeError("Retention aggregate did not verify")
        destination.mkdir(parents=True, exist_ok=True)
        for name, ext in (
            ("report", "json"),
            ("svg", "svg"),
            ("pdf", "pdf"),
            ("png", "png"),
        ):
            output_path = destination / f"retention.{ext}"
            output_path.write_bytes(result.outputs[name].read_bytes())
            print(
                "RETENTION_DIAGNOSTIC",
                checked.run_id,
                name,
                hashlib.sha256(output_path.read_bytes()).hexdigest(),
                str(output_path),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    run(
        Path.cwd(),
        args.scores.resolve(),
        args.selections.resolve(),
        args.destination.resolve(),
    )
