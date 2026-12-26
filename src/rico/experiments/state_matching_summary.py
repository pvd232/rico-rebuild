"""Aggregate matched state-matching fits from authenticated VIPER records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from viper import api, execution, ontology
from viper.artifact_values import ArtifactPointer, Readable
from viper.authoring import StageInputDraft, input, plan, stage
from viper.catalog import MeasurementQuery, catalog
from viper.config import DiagnosticConfig
from viper.metrics import FloatComparator, MetricDependency, measure, metric
from viper.outputs import output
from viper.roles import DataRole
from viper.stages import StageContext, diagnostic

from rico.domain.mil.fit_folds import SEEDS, fold_partition
from rico.domain.mil.serialization import file_sha256, load_tensor_file, tensor_sha256
from rico.experiments.region_alignment_summary import interval
from rico.files import open_binary

ARMS = ("mean_full", "global_fixed_basis", "global_refit_basis")
CONTRASTS = ("residual_gain", "basis_gain", "total_gain")
AXIS = Path("experiments/graph_diagnostics/fit_fold_axis.json")
MEMBERSHIP = Path("configs/inputs/txpert_partition.json")
PRIOR_SHA = "30a294c98a3481a428add1151da4d984215ad8796059c9a7b116dd3d8be12e77"


def verify_source(
    raw: bytes, receipt: dict[str, Any], run_id: str, stage_id: str, name: str
) -> None:
    if (
        len(raw) != receipt["bytes"]
        or hashlib.sha256(raw).hexdigest() != receipt["sha256"]
    ):
        raise ValueError("Native state-matching source bytes differ")
    pointer = ArtifactPointer.model_validate(receipt["pointer"])
    if (
        Path(pointer.run.stored_at.path).parent.name != run_id
        or pointer.artifact.stage_id != stage_id
        or pointer.artifact.artifact_name != name
    ):
        raise ValueError("Native state-matching source selection differs")


def read_rows(
    rows: list[dict[str, Any]], proof: dict[str, Any], read: Callable[[str], bytes]
) -> list[dict[str, Any]]:
    if len(rows) != 27 or set(proof) != {row["key"] for row in rows}:
        raise ValueError("Incomplete matched source receipts")
    out = []
    for row in rows:
        key = row["key"]
        record = proof[key]
        if record["run_id"] != row["run_id"]:
            raise ValueError("Native terminal identity differs")
        data = {}
        for name, stage_id, artifact_name in (
            ("report", "score_retention_outer_fold", "report"),
            ("training", "train_shared_program", "training_record"),
        ):
            raw = read(key + "_" + name)
            verify_source(raw, record[name], row["run_id"], stage_id, artifact_name)
            data[name] = json.loads(raw)
        out.append(dict(row, **data))
    return out


def geometry_records(
    proof: dict[str, Any], read: Callable[[str], bytes]
) -> dict[tuple[int, str], dict[str, Any]]:
    if len(proof) != 6:
        raise ValueError("Missing geometry receipts")
    result = {}
    for key, v in proof.items():
        raw = read(key)
        stage_id = f"prepare_state_matching_{v['fold']}_{v['arm']}"
        verify_source(raw, v, v["run_id"], stage_id, "diagnostics")
        row = json.loads(raw)
        if row["fold"] != v["fold"] or row["arm"] != v["arm"]:
            raise ValueError("Geometry proof scope differs")
        result[(row["fold"], row["arm"])] = row
    return result


def verify_geometry(
    axis: dict[str, list[str]], geometry: dict[tuple[int, str], dict[str, Any]]
) -> None:
    for f in range(3):
        b = geometry[(f, "global_fixed_basis")]
        c = geometry[(f, "global_refit_basis")]
        if (
            b["global_residual_sha256"] != c["global_residual_sha256"]
            or b["global_control_mean_sha256"] != c["global_control_mean_sha256"]
            or b["fit_cell_ids_sha256"] != c["fit_cell_ids_sha256"]
            or b["fit"] != fold_partition(axis, f)["fit"]
            or c["fit"] != b["fit"]
            or b["basis_sha256"] != b["ot_basis_sha256"]
            or c["ot_basis_sha256"] != b["ot_basis_sha256"]
        ):
            raise ValueError("Residual/basis isolation failed")


def validate_trial(
    row: dict[str, Any],
    baseline: dict[str, Any],
    part: dict[str, list[str]],
    geometry: dict[tuple[int, str], dict[str, Any]],
    prior_ids: dict[tuple[int, int], str],
) -> None:
    arm, f, seed = row["arm"], row["fold"], row["seed"]
    report, t = row["report"], row["training"]
    hold = part["hold"][:-354]
    a = baseline["training"]
    scope = t["external_preparation"]
    if (
        report["fold"] != f
        or report["seed"] != seed
        or report["perts"] != hold
        or report["outer_truth_sha256"] != baseline["report"]["outer_truth_sha256"]
        or report["original_tune_hold_access"]
        or t["HOLD_outcome_access"]
        or t["architecture"] != a["architecture"]
        or t["seed"] != seed
        or not t["fresh_teacher"]
        or not t["fresh_predictor"]
        or t["selection"]["split"] != "tune"
        or t["selection"]["metric"] != "pearson_delta"
        or t["selected_epoch"] != report["epoch"]
        or scope["fit"] != len(part["fit"])
        or scope["tune"] != 82
        or scope["fit_fold"] != f
        or scope["original_tune_hold_outcomes_access"]
        or scope["hold_outcomes_in_training_inputs"]
        or scope["teacher_observation"] != "repeated_fit_population_mean"
    ):
        raise ValueError(f"Unmatched trial {arm} {f} {seed}")
    if arm == "mean_full":
        if (
            row["run_id"] != prior_ids[(f, seed)]
            or t["basis_sha256"]
            != geometry[(f, "global_fixed_basis")]["ot_basis_sha256"]
        ):
            raise ValueError("Historical A control differs")
    else:
        g = geometry[(f, arm)]
        if (
            scope["state_matching_arm"] != arm
            or t["basis_sha256"] != g["basis_sha256"]
            or scope["global_residual_sha256"] != g["global_residual_sha256"]
            or scope["source_manifest_sha256"]
            != a["external_preparation"]["source_manifest_sha256"]
        ):
            raise ValueError("New bank differs from declared intervention")


def summarize_arms(
    matrices: dict[str, dict[str, np.ndarray]],
    inner: dict[str, list[float]],
    masks: np.ndarray,
    rows: list[dict[str, Any]],
    columns: tuple[str, ...],
) -> dict[str, Any]:
    arms = {}
    for arm, v in matrices.items():
        arms[arm] = dict(
            inner=float(np.mean(inner[arm])),
            outer=float(v["pearson"].mean()),
            published=float(v["pearson"][:, masks].mean()),
            additional=float(v["pearson"][:, ~masks].mean()),
            **{k: float(v[k].mean()) for k in columns if k != "pearson"},
            predictor_pass_seconds_mean=float(
                np.mean(
                    [
                        sum(
                            h.get("pass_seconds", 0.0) for h in r["training"]["history"]
                        )
                        for r in rows
                        if r["arm"] == arm
                    ]
                )
            ),
            predictor_peak_vram_bytes=max(
                int(h.get("predictor_peak_vram_bytes", 0))
                for r in rows
                if r["arm"] == arm
                for h in r["training"]["history"]
            ),
            selected_epochs=[
                r["training"]["selected_epoch"] for r in rows if r["arm"] == arm
            ],
        )
    return arms


def summarize(
    axis: dict[str, list[str]],
    published: set[str],
    rows: list[dict[str, Any]],
    geometry: dict[tuple[int, str], dict[str, Any]],
    prior: dict[str, Any],
) -> dict[str, Any]:
    names = axis["fit"]
    lookup = {p: i for i, p in enumerate(names)}
    masks = np.asarray([p in published for p in names])
    columns = (
        "pearson",
        "decoder",
        "adjusted_effective",
        "adjusted_quality",
        "adjusted_mixture",
    )
    matrices = {
        arm: {k: np.full((len(SEEDS), len(names)), np.nan) for k in columns}
        for arm in ARMS
    }
    inner = {arm: [] for arm in ARMS}
    A = {(r["fold"], r["seed"]): r for r in rows if r["arm"] == "mean_full"}
    prior_ids = {
        (r["fold"], r["seed"]): r["run_id"]
        for r in prior["runs"]
        if r["arm"] == "mean_full"
    }
    if len(A) != 9 or len(prior_ids) != 9:
        raise ValueError("Historical A controls missing")
    verify_geometry(axis, geometry)
    ids = set()
    for row in rows:
        arm, f, seed = row["arm"], row["fold"], row["seed"]
        report = row["report"]
        if row["run_id"] in ids:
            raise ValueError("Duplicate native terminal")
        part = fold_partition(axis, f)
        validate_trial(row, A[(f, seed)], part, geometry, prior_ids)
        hold = part["hold"][:-354]
        ids.add(row["run_id"])
        indices = [lookup[p] for p in hold]
        seed_idx = SEEDS.index(seed)
        for k in columns:
            values = np.asarray(report["measurements"]["on"][k], dtype=float)
            dest = matrices[arm][k][seed_idx]
            if (
                len(values) != len(indices)
                or not np.isfinite(values).all()
                or np.isfinite(dest[indices]).any()
            ):
                raise ValueError("Invalid or repeated matched observation")
            dest[indices] = values
        if (
            abs(
                matrices[arm]["pearson"][seed_idx, indices].mean()
                - report["outer_pearson"]
            )
            > 1e-12
        ):
            raise ValueError("Outer metric differs")
        inner[arm].append(report["inner_pearson"])
    if len(rows) != 27 or not all(
        np.isfinite(v).all() for arm in ARMS for v in matrices[arm].values()
    ):
        raise ValueError("Incomplete matched outcomes")
    arms = summarize_arms(matrices, inner, masks, rows, columns)
    if abs(arms["mean_full"]["outer"] - prior["arms"]["mean_full"]["outer"]) > 1e-12:
        raise ValueError("A scores differ from prior native aggregate")
    a, b, c = (matrices[arm]["pearson"] for arm in ARMS)
    contrasts = {}
    for k, v in zip(CONTRASTS, (a - b, b - c, a - c), strict=True):
        contrasts[k] = dict(
            value=float(v.mean()),
            interval=interval(v.mean(0)),
            seed_delta=v.mean(1).tolist(),
            published=float(v[:, masks].mean()),
            additional=float(v[:, ~masks].mean()),
        )
    return dict(
        arms=arms,
        contrasts=contrasts,
        geometry=list(geometry.values()),
        runs=[{k: r[k] for k in ("arm", "fold", "seed", "run_id")} for r in rows],
        original_tune_hold_access=False,
    )


def reference_geometry(
    context: StageContext[DiagnosticConfig], axis: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """Reconstruct A's geometry statistics from exact prior native records."""
    proof = json.loads(context.input_file("reference_proof").read_text())
    population = context.input_file("reference_population")
    strata = context.input_file("reference_strata")
    if (
        file_sha256(population)
        != "f745b57fbd92f93527261a76538e0955d8ec9158b84d03c62b7d658cbaf159c2"
        or file_sha256(strata)
        != "e7ca83ef126e25f694f4b2e9033bdf381b3845a1970f3002a1290514edaf2231"
    ):
        raise ValueError("Historical geometry source differs")
    reliability = json.loads(strata.read_text())
    half = dict(
        zip(
            reliability["perturbations"],
            reliability["per_query"]["half_all"],
            strict=True,
        )
    )
    records = []
    with open_binary(population) as stream, np.load(stream, allow_pickle=False) as pop:
        index = {p: i for i, p in enumerate(pop["perturbation_labels"].astype(str))}
        residual = pop["residuals"]
        for fold in range(3):
            p = proof[str(fold)]
            state = load_tensor_file(
                context.input_file(f"reference_dep_{fold}"),
                device="cpu",
                expected_sha256=p["sha256"],
            )
            if tensor_sha256(state["basis"]) != p["basis_sha256"]:
                raise ValueError("Historical OT basis differs")
            fit = fold_partition(axis, fold)["fit"]
            basis = state["basis"].numpy()
            response = residual[[index[k] for k in fit]]
            error = np.linalg.norm(
                response - (response @ basis) @ basis.T, axis=1
            ) / np.sqrt(response.shape[1])
            records.append(
                dict(
                    fold=fold,
                    arm="mean_full",
                    fit=fit,
                    basis_sha256=p["basis_sha256"],
                    population_reconstruction_rms=float(np.sqrt(np.mean(error**2))),
                    population_reconstruction_median=float(np.median(error)),
                    reliability_median=float(state["reliability_raw"].median()),
                    off_basis_reliability_median=float(
                        state["off_basis"]["reliability"].median()
                    ),
                    split_half=[half[k] for k in fit],
                )
            )
    return records


@diagnostic(config=DiagnosticConfig)
def aggregate(context: StageContext[DiagnosticConfig]) -> None:
    def read(name: str) -> bytes:
        return context.input_file(name).read_bytes()

    raw = read("prior")
    if hashlib.sha256(raw).hexdigest() != PRIOR_SHA:
        raise ValueError("Prior native aggregate differs")
    rows = read_rows(json.loads(read("runs")), json.loads(read("source_proof")), read)
    geometry = geometry_records(json.loads(read("geometry_proof")), read)
    axis = json.loads(read("axis"))
    result = summarize(
        axis,
        set(json.loads(read("membership"))["fit"]),
        rows,
        geometry,
        json.loads(raw),
    )
    result["reference_geometry"] = reference_geometry(context, axis)
    context.outputs["report"].write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def scalar(report: Readable, arm: str) -> float:
    return float(json.loads(report.read_text())["arms"][arm]["outer"])


def contrast(report: Readable, key: str, endpoint: int | None = None) -> float:
    row = json.loads(report.read_text())["contrasts"][key]
    return float(row["value"] if endpoint is None else row["interval"][endpoint])


@metric(metric_id="state_ot")
def ot(report: Readable) -> float:
    return scalar(report, "mean_full")


@metric(metric_id="state_global_fixed")
def fixed(report: Readable) -> float:
    return scalar(report, "global_fixed_basis")


@metric(metric_id="state_global_refit")
def refit(report: Readable) -> float:
    return scalar(report, "global_refit_basis")


@metric(metric_id="state_residual_gain")
def residual_gain(report: Readable) -> float:
    return contrast(report, "residual_gain")


@metric(metric_id="state_basis_gain")
def basis_gain(report: Readable) -> float:
    return contrast(report, "basis_gain")


@metric(metric_id="state_total_gain")
def total_gain(report: Readable) -> float:
    return contrast(report, "total_gain")


@metric(metric_id="state_residual_low")
def residual_low(report: Readable) -> float:
    return contrast(report, "residual_gain", 0)


@metric(metric_id="state_residual_high")
def residual_high(report: Readable) -> float:
    return contrast(report, "residual_gain", 1)


@metric(metric_id="state_basis_low")
def basis_low(report: Readable) -> float:
    return contrast(report, "basis_gain", 0)


@metric(metric_id="state_basis_high")
def basis_high(report: Readable) -> float:
    return contrast(report, "basis_gain", 1)


@metric(metric_id="state_total_low")
def total_low(report: Readable) -> float:
    return contrast(report, "total_gain", 0)


@metric(metric_id="state_total_high")
def total_high(report: Readable) -> float:
    return contrast(report, "total_gain", 1)


METRICS = (
    ot,
    fixed,
    refit,
    residual_gain,
    basis_gain,
    total_gain,
    residual_low,
    residual_high,
    basis_low,
    basis_high,
    total_low,
    total_high,
)
METRIC_IDS = (
    "state_ot",
    "state_global_fixed",
    "state_global_refit",
    "state_residual_gain",
    "state_basis_gain",
    "state_total_gain",
    "state_residual_low",
    "state_residual_high",
    "state_basis_low",
    "state_basis_high",
    "state_total_low",
    "state_total_high",
)


def expected_values(report: dict[str, Any]) -> dict[str, float]:
    return dict(
        zip(
            METRIC_IDS,
            [report["arms"][a]["outer"] for a in ARMS]
            + [report["contrasts"][k]["value"] for k in CONTRASTS]
            + [v for k in CONTRASTS for v in report["contrasts"][k]["interval"]],
            strict=True,
        )
    )


def export_citations(root: Path, run_id: str, destination: Path) -> dict[str, Any]:
    if api.verify_run(run=run_id, root=root).status != "ok":
        raise ValueError("Aggregate does not verify")
    index = catalog(root=root)
    rows = index.measurements(
        MeasurementQuery(
            run_ids=(run_id,),
            stage_ids=("aggregate_state_matching",),
            metric_ids=METRIC_IDS,
            limit=len(METRIC_IDS),
        )
    ).items
    if len(rows) != len(METRIC_IDS) or {r.metric_id for r in rows} != set(METRIC_IDS):
        raise ValueError("Expected exactly one native citation per metric")
    citations = {}
    for row in rows:
        v = index.resolve(row.citation)
        if (
            not isinstance(v, ontology.Result)
            or not isinstance(row.value, float)
            or not isinstance(v.value, float)
            or v.value.hex() != row.value.hex()
        ):
            raise ValueError("Native citation value differs")
        citations[row.metric_id] = dict(
            value=v.value,
            citation=row.citation.model_dump(mode="json"),
            measurement=row.measurement.model_dump(mode="json"),
            run_id=run_id,
            numerical_evidence="native_binary64",
        )
    destination.write_text(json.dumps(citations, indent=2, allow_nan=False) + "\n")
    return citations


def aggregate_run(root: Path, compact: Path, destination: Path) -> str:
    rows = json.loads((compact / "runs.json").read_text())
    source = json.loads((compact / "source_proof.json").read_text())
    gproof = json.loads((compact / "geometry_proof.json").read_text())

    def read(name: str) -> bytes:
        return (compact / (name + ".json")).read_bytes()

    read_rows(rows, source, read)
    geometry_records(gproof, read)
    bindings: dict[str, StageInputDraft] = {}
    for row in rows:
        for name, role in (("report", DataRole.TEST), ("training", DataRole.TUNE)):
            key = row["key"] + "_" + name
            bindings[key] = input(
                key,
                path=(compact / (key + ".json")).relative_to(root).as_posix(),
                data_role=role,
            )
    for key in gproof:
        bindings[key] = input(
            key,
            path=(compact / (key + ".json")).relative_to(root).as_posix(),
            data_role=DataRole.TUNE,
        )
    for key, path, role in (
        ("axis", root / AXIS, DataRole.TRAIN),
        ("membership", root / MEMBERSHIP, DataRole.TRAIN),
        ("prior", compact / "prior.json", DataRole.TEST),
        ("runs", compact / "runs.json", DataRole.TRAIN),
        ("source_proof", compact / "source_proof.json", DataRole.TEST),
        ("geometry_proof", compact / "geometry_proof.json", DataRole.TEST),
    ):
        bindings[key] = input(
            key, path=path.relative_to(root).as_posix(), data_role=role
        )
    reference = {
        "reference_population": compact / "reference_population.npz",
        "reference_strata": compact / "reference_strata.json",
        "reference_proof": compact / "reference_proof.json",
    }
    reference.update(
        {f"reference_dep_{f}": compact / f"reference_dep_{f}.pt" for f in range(3)}
    )
    for key, path in reference.items():
        bindings[key] = input(
            key, path=path.relative_to(root).as_posix(), data_role=DataRole.TUNE
        )
    declaration = stage(
        aggregate,
        stage_id="aggregate_state_matching",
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
    verified = api.verify_run(run=result.path)
    if result.status != "succeeded" or verified.status != "ok":
        raise RuntimeError("Native state matching aggregate failed")
    destination.mkdir(parents=True, exist_ok=True)
    raw = result.outputs["report"].read_bytes()
    (destination / "report.json").write_bytes(raw)
    cites = export_citations(root, verified.run_id, destination / "citations.json")
    expected = expected_values(json.loads(raw))
    if any(float(v["value"]).hex() != expected[k].hex() for k, v in cites.items()):
        raise ValueError("Citation export differs from aggregate")
    print("STATE_MATCHING_AGGREGATE", verified.run_id, flush=True)
    return verified.run_id
