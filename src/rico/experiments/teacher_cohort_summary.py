"""Aggregate exact outer-FIT observations and issue citation-backed figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from viper import api, execution, ontology
from viper.artifact_values import ArtifactPointer, Readable
from viper.artifacts import artifact
from viper.authoring import StageInputDraft, input, plan, stage
from viper.catalog import MeasurementQuery, catalog
from viper.config import DiagnosticConfig
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.experiments.region_alignment_summary import interval

ARMS = ("published", "full", "additional", "mean_published", "mean_full")
PRIOR = Path("experiments/fit_retention/evidence/summary.json")
PRIOR_NATIVE = Path(".viper/repair/teacher_cohort/prior-retention-native.json")
PRIOR_NATIVE_SHA = "d6159ee20e0eed65cd011bbc18aada7de89f838b98eb9dc647bf1be6dd7ce5d2"
FULL_EVIDENCE = Path("experiments/graph_diagnostics/prospective/evidence")
AXIS = Path("experiments/graph_diagnostics/fit_fold_axis.json")
MEMBERSHIP = Path("configs/inputs/txpert_partition.json")


def check_treatment(
    arm: str,
    training: dict[str, Any],
    retained: list[str],
    published: set[str],
    matched: dict[str, Any] | None,
) -> None:
    scope = training["external_preparation"]
    if arm.startswith("mean_"):
        assert matched is not None
        if (
            training["basis_sha256"] != matched["training"]["basis_sha256"]
            or scope["teacher_observation"] != "repeated_fit_population_mean"
            or scope["retention_arm"] != arm
            or scope["published_count"] != sum(p in published for p in retained)
            or scope["additional_count"] != sum(p not in published for p in retained)
        ):
            raise ValueError(
                "Mean arm changed more than the teacher's cell observations"
            )
    if arm == "additional" and (
        scope["retention_arm"] != arm
        or scope["published_count"] != 0
        or scope["additional_count"] != len(retained)
    ):
        raise ValueError("Additional-only membership differs")


def summarize(
    axis: dict[str, list[str]], published: set[str], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Require all 45 matched observations and pair on the same query and seed."""
    names = axis["fit"]
    lookup = {p: i for i, p in enumerate(names)}
    matrices = {arm: np.full((len(SEEDS), len(names)), np.nan) for arm in ARMS}
    inner: dict[str, list[float]] = {arm: [] for arm in ARMS}
    control = {(r["fold"], r["seed"]): r for r in rows if r["arm"] == "full"}
    controls_by_arm = {
        (r["fold"], r["seed"], r["arm"]): r
        for r in rows
        if r["arm"] in ("full", "published")
    }
    run_ids = set()
    for row in rows:
        arm, fold, seed = row["arm"], row["fold"], row["seed"]
        report, training = row["report"], row["training"]
        baseline = control[(fold, seed)]
        partition = fold_partition(axis, fold)
        hold = partition["hold"][:-354]
        retained = partition["fit"]
        if arm in ("published", "mean_published"):
            retained = [p for p in retained if p in published]
        elif arm == "additional":
            retained = [p for p in retained if p not in published]
        scope = training["external_preparation"]
        if (
            row["run_id"] in run_ids
            or report["fold"] != fold
            or report["seed"] != seed
            or report["perts"] != hold
            or report["outer_truth_sha256"] != baseline["report"]["outer_truth_sha256"]
            or report["original_tune_hold_access"]
            or training["HOLD_outcome_access"]
            or training["architecture"] != baseline["training"]["architecture"]
            or training["seed"] != seed
            or not training["fresh_teacher"]
            or not training["fresh_predictor"]
            or training["selection"]["split"] != "tune"
            or training["selection"]["metric"] != "pearson_delta"
            or training["selected_epoch"] != report["epoch"]
            or scope["fit"] != len(retained)
            or scope["tune"] != 82
            or scope["fit_fold"] != fold
            or scope["original_tune_hold_outcomes_access"]
            or scope["hold_outcomes_in_training_inputs"]
        ):
            raise ValueError(f"Unmatched run: {arm}, {fold}, {seed}")
        run_ids.add(row["run_id"])
        matched = controls_by_arm.get((fold, seed, arm.removeprefix("mean_")))
        check_treatment(arm, training, retained, published, matched)
        per_query = np.asarray(report["measurements"]["on"]["pearson"], dtype=float)
        indices = [lookup[p] for p in hold]
        dest = matrices[arm][SEEDS.index(seed)]
        if (
            np.isfinite(dest[indices]).any()
            or not np.isfinite(per_query).all()
            or abs(per_query.mean() - report["outer_pearson"]) > 1e-12
        ):
            raise ValueError("Invalid or duplicate outer observation")
        dest[indices] = per_query
        inner[arm].append(report["inner_pearson"])
    if len(rows) != 45 or not all(
        np.isfinite(m).all() and len(inner[k]) == 9 for k, m in matrices.items()
    ):
        raise ValueError("Incomplete matched factorial")
    pub = np.asarray([p in published for p in names])
    summaries = {
        arm: dict(
            inner=float(np.mean(inner[arm])),
            outer=float(m.mean()),
            published=float(m[:, pub].mean()),
            additional=float(m[:, ~pub].mean()),
        )
        for arm, m in matrices.items()
    }
    mil = matrices["full"] - matrices["published"]
    mean = matrices["mean_full"] - matrices["mean_published"]
    contrasts = {}
    for key, delta in (
        ("mil_gain", mil),
        ("mean_gain", mean),
        ("interaction", mil - mean),
    ):
        contrasts[key] = dict(
            value=float(delta.mean()),
            interval=interval(delta.mean(0)),
            seed_delta=delta.mean(1).tolist(),
        )
    return dict(
        arms=summaries,
        contrasts=contrasts,
        runs=[{k: row[k] for k in ("arm", "fold", "seed", "run_id")} for row in rows],
        original_tune_hold_access=False,
    )


def verify_prior_rows(rows: list[dict[str, Any]], native: dict[str, Any]) -> None:
    """Compare reused controls to the exact previously verified native aggregate."""
    if native["original_tune_hold_access"]:
        raise ValueError("Historical aggregate scope differs")
    old = {(row["arm"], row["fold"], row["seed"]): row for row in native["runs"]}
    for row in rows:
        if row["arm"] not in ("full", "published"):
            continue
        expected = old[(row["arm"], row["fold"], row["seed"])]
        report = row["report"]
        if (
            row["run_id"] != expected["run_id"]
            or report["perts"] != expected["perts"]
            or report["measurements"]["on"]["pearson"] != expected["per_query"]
            or report["inner_pearson"] != expected["inner_pearson"]
            or report["outer_pearson"] != expected["outer_pearson"]
            or report["epoch"] != expected["selected_epoch"]
        ):
            raise ValueError(
                "Reused historical control differs from verified native aggregate"
            )


def full_control_sources(
    root: Path, fold: int, seed: int, run_id: str
) -> tuple[Path, Path]:
    """Authenticate compact original full-control evidence, without fetching a model."""
    folder = root / FULL_EVIDENCE / f"fold{fold}/fold{fold}_{seed}_control"
    for line in (folder / "receipt.sha").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Original full-control compact receipt differs")
    score = folder / "score.json"
    training = folder / "training.json"
    if json.loads(score.read_text())["run_id"] != run_id:
        raise ValueError("Original full-control terminal identity differs")
    return score, training


def verify_compact_sources(
    rows: list[dict[str, Any]], proof: dict[str, Any], read: Callable[[str], bytes]
) -> None:
    """Authenticate compact native source bytes against their immutable receipts."""
    if len(rows) != 45 or set(proof) != {row["key"] for row in rows}:
        raise ValueError("Incomplete compact native source proof")
    for row in rows:
        key = row["key"]
        entry = proof[key]
        if entry["run_id"] != row["run_id"]:
            raise ValueError("Compact source run identity differs")
        for name, stage_id, artifact_name in (
            ("report", "score_retention_outer_fold", "report"),
            ("training", "train_shared_program", "training_record"),
        ):
            receipt = entry[name]
            raw = read(key + "_" + name)
            if (
                len(raw) != receipt["bytes"]
                or hashlib.sha256(raw).hexdigest() != receipt["sha256"]
            ):
                raise ValueError("Compact native source bytes differ")
            if row["arm"] == "full":
                if (
                    receipt["historical_verified_aggregate"]
                    != "01MANZ9E7VCAQ8EFJXP0JSFKKN"
                ):
                    raise ValueError("Historical full-control provenance differs")
            else:
                pointer = ArtifactPointer.model_validate(receipt["pointer"])
                if (
                    Path(pointer.run.stored_at.path).parent.name != row["run_id"]
                    or pointer.artifact.stage_id != stage_id
                    or pointer.artifact.artifact_name != artifact_name
                ):
                    raise ValueError("Compact native artifact selection differs")


@diagnostic(config=DiagnosticConfig)
def aggregate(context: StageContext[DiagnosticConfig]) -> None:
    axis = json.loads(context.input_file("axis").read_text())
    published = set(json.loads(context.input_file("membership").read_text())["fit"])
    plan_rows = json.loads(context.input_file("runs").read_text())
    if "source_proof" in context.inputs:
        proof = json.loads(context.input_file("source_proof").read_text())
        verify_compact_sources(
            plan_rows, proof, lambda name: context.input_file(name).read_bytes()
        )
    rows = [
        dict(
            row,
            report=json.loads(context.input_file(row["key"] + "_report").read_text()),
            training=json.loads(
                context.input_file(row["key"] + "_training").read_text()
            ),
        )
        for row in plan_rows
    ]
    raw = context.input_file("prior_native_report").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PRIOR_NATIVE_SHA:
        raise ValueError("Prior native retention report identity differs")
    verify_prior_rows(rows, json.loads(raw))
    result = summarize(axis, published, rows)
    context.outputs["report"].write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def value(report: Readable, arm: str) -> float:
    return float(json.loads(report.read_text())["arms"][arm]["outer"])


@metric(metric_id="cohort_mil_published")
def mil_published(report: Readable) -> float:
    return value(report, "published")


@metric(metric_id="cohort_mil_full")
def mil_full(report: Readable) -> float:
    return value(report, "full")


@metric(metric_id="cohort_mil_additional")
def mil_additional(report: Readable) -> float:
    return value(report, "additional")


@metric(metric_id="cohort_mean_published")
def mean_published(report: Readable) -> float:
    return value(report, "mean_published")


@metric(metric_id="cohort_mean_full")
def mean_full(report: Readable) -> float:
    return value(report, "mean_full")


@metric(metric_id="cohort_mil_gain")
def mil_gain(report: Readable) -> float:
    return float(json.loads(report.read_text())["contrasts"]["mil_gain"]["value"])


@metric(metric_id="cohort_mean_gain")
def mean_gain(report: Readable) -> float:
    return float(json.loads(report.read_text())["contrasts"]["mean_gain"]["value"])


@metric(metric_id="cohort_teacher_interaction")
def interaction(report: Readable) -> float:
    return float(json.loads(report.read_text())["contrasts"]["interaction"]["value"])


@metric(metric_id="cohort_teacher_interaction_low")
def interaction_low(report: Readable) -> float:
    return float(
        json.loads(report.read_text())["contrasts"]["interaction"]["interval"][0]
    )


@metric(metric_id="cohort_teacher_interaction_high")
def interaction_high(report: Readable) -> float:
    return float(
        json.loads(report.read_text())["contrasts"]["interaction"]["interval"][1]
    )


METRICS = (
    mil_published,
    mil_full,
    mil_additional,
    mean_published,
    mean_full,
    mil_gain,
    mean_gain,
    interaction,
    interaction_low,
    interaction_high,
)
METRIC_IDS = (
    "cohort_mil_published",
    "cohort_mil_full",
    "cohort_mil_additional",
    "cohort_mean_published",
    "cohort_mean_full",
    "cohort_mil_gain",
    "cohort_mean_gain",
    "cohort_teacher_interaction",
    "cohort_teacher_interaction_low",
    "cohort_teacher_interaction_high",
)


def aggregate_run(root: Path, scores: Path, work: Path) -> str:
    prior = json.loads((root / PRIOR).read_text())
    old = {(r["arm"], r["fold"], r["seed"]): r for r in prior["runs"]}
    bindings: dict[str, StageInputDraft] = {}
    rows = []
    for fold in range(3):
        for seed in SEEDS:
            for arm in ARMS:
                key = f"f{fold}_{seed}_{arm}"
                if arm in ("full", "published"):
                    run_id = old[(arm, fold, seed)]["run_id"]
                    reference = run_id
                else:
                    receipt = json.loads(
                        (scores / f"fold{fold}_{arm}_{seed}_receipt.json").read_text()
                    )
                    run_id = receipt["run_id"]
                    reference = ArtifactPointer.model_validate(
                        receipt["native"]["report"]["pointer"]
                    ).run
                if arm == "full":
                    report_path, training_path = full_control_sources(
                        root, fold, seed, run_id
                    )
                    bindings[key + "_report"] = input(
                        key + "_report",
                        path=report_path.relative_to(root).as_posix(),
                        data_role=DataRole.TEST,
                    )
                    bindings[key + "_training"] = input(
                        key + "_training",
                        path=training_path.relative_to(root).as_posix(),
                        data_role=DataRole.TUNE,
                    )
                else:
                    if api.verify_run(run=reference, root=root).status != "ok":
                        raise ValueError(f"Unverified run {run_id}")
                    bindings[key + "_report"] = artifact(
                        reference,
                        "report",
                        stage="score_retention_outer_fold",
                        root=root,
                    )
                    bindings[key + "_training"] = artifact(
                        reference,
                        "training_record",
                        stage="train_shared_program",
                        root=root,
                    )
                rows.append(dict(key=key, arm=arm, fold=fold, seed=seed, run_id=run_id))
    work.mkdir(parents=True, exist_ok=True)
    packet = work / "runs.json"
    packet.write_text(json.dumps(rows, indent=2) + "\n")
    for key, path in (
        ("axis", root / AXIS),
        ("membership", root / MEMBERSHIP),
        ("runs", packet),
    ):
        bindings[key] = input(
            key, path=path.relative_to(root).as_posix(), data_role=DataRole.TRAIN
        )
    return execute_aggregate(root, bindings)


def compact_aggregate_run(root: Path, compact: Path) -> str:
    """Declare verified native report bytes and their source receipts as inputs.

    This recovery mode binds the exact authenticated native artifacts rather than
    materializing every historical training checkpoint again.
    """
    rows = json.loads((compact / "runs.json").read_text())
    proof = json.loads((compact / "source-proof.json").read_text())
    verify_compact_sources(
        rows, proof, lambda name: (compact / (name + ".json")).read_bytes()
    )
    bindings: dict[str, StageInputDraft] = {}
    for row in rows:
        key = row["key"]
        for name, role in (("report", DataRole.TEST), ("training", DataRole.TUNE)):
            path = compact / f"{key}_{name}.json"
            bindings[key + "_" + name] = input(
                key + "_" + name, path=path.relative_to(root).as_posix(), data_role=role
            )
    for key, path, role in (
        ("axis", root / AXIS, DataRole.TRAIN),
        ("membership", root / MEMBERSHIP, DataRole.TRAIN),
        ("runs", compact / "runs.json", DataRole.TRAIN),
        ("source_proof", compact / "source-proof.json", DataRole.TEST),
    ):
        bindings[key] = input(
            key, path=path.relative_to(root).as_posix(), data_role=role
        )
    return execute_aggregate(root, bindings)


def execute_aggregate(root: Path, bindings: dict[str, StageInputDraft]) -> str:
    prior_native = root / PRIOR_NATIVE
    if hashlib.sha256(prior_native.read_bytes()).hexdigest() != PRIOR_NATIVE_SHA:
        raise ValueError("Missing exact prior native aggregate report")
    bindings["prior_native_report"] = input(
        "prior_native_report", path=PRIOR_NATIVE.as_posix(), data_role=DataRole.TEST
    )
    declaration = stage(
        aggregate,
        stage_id="aggregate_teacher_cohort",
        inputs=bindings,
        outputs={
            "report": output(relative_path="report.json", data_role=DataRole.TEST)
        },
        computations=tuple(
            measure(
                m,
                dependencies=(
                    MetricDependency(
                        source="artifact", name="report", data_role=DataRole.TEST
                    ),
                ),
                comparator=FloatComparator(mode="exact"),
            )
            for m in METRICS
        ),
        reuse="never",
        file_access="declared",
    )
    result = execution.run(
        plan(stage=declaration, output="report", framework="numpy", seed=123465),
        root=root,
    )
    checked = api.verify_run(run=result.path)
    if result.status != "succeeded" or checked.status != "ok":
        raise RuntimeError("Unverified aggregate")
    print("TEACHER_COHORT_AGGREGATE", checked.run_id, flush=True)
    return checked.run_id


def export_citations(root: Path, run_id: str, destination: Path) -> None:
    """Resolve each plotted scalar from its actual Viper catalog occurrence."""
    if api.verify_run(run=run_id, root=root).status != "ok":
        raise ValueError("Aggregate does not verify")
    index = catalog(root=root)
    rows = index.measurements(
        MeasurementQuery(
            run_ids=(run_id,),
            stage_ids=("aggregate_teacher_cohort",),
            metric_ids=METRIC_IDS,
            limit=len(METRIC_IDS),
        )
    ).items
    if len(rows) != len(METRIC_IDS) or {r.metric_id for r in rows} != set(METRIC_IDS):
        raise ValueError("Expected exactly one native citation for each plotted metric")
    citations = {}
    for row in rows:
        resolved = index.resolve(row.citation)
        if not isinstance(resolved, ontology.Result) or not isinstance(
            row.value, float
        ):
            raise ValueError("Expected scalar citation")
        # These statistics are recorded native binary64 scalars, rather than
        # certified rational expressions. The already verified producer run and
        # immutable catalog citation authenticate the recorded value.
        value = resolved.value
        if not isinstance(value, float) or value.hex() != row.value.hex():
            raise ValueError("Citation value differs from the verified metric")
        citations[row.metric_id] = dict(
            value=value,
            numerical_evidence="native_binary64",
            citation=row.citation.model_dump(mode="json"),
            measurement=row.measurement.model_dump(mode="json"),
            run_id=run_id,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(citations, indent=2, allow_nan=False) + "\n")
    print(
        "TEACHER_COHORT_CITATIONS",
        hashlib.sha256(destination.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path)
    parser.add_argument(
        "--compact-inputs", type=Path, help="Verified compact native source recovery"
    )
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--aggregate-run", help="Reuse a verified aggregate run ID")
    args = parser.parse_args()
    root = Path.cwd()
    destination = args.destination.resolve()
    if args.aggregate_run:
        run_id = args.aggregate_run
    elif args.compact_inputs:
        run_id = compact_aggregate_run(root, args.compact_inputs.resolve())
    elif args.scores:
        run_id = aggregate_run(root, args.scores.resolve(), destination)
    else:
        parser.error("Provide --scores, --compact-inputs, or --aggregate-run")
    export_citations(root, run_id, destination / "citations.json")
